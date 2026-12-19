import logging
from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest
from PIL import ImageFont

from translate_pdf.ocr2pdf.model.layout_box import LayoutBox
from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.ocr2pdf.model.text_fragment import TextFragment
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils.document_page import read_document_page
from translate_pdf.shared.document.model.formula_mark import FormulaMark
from translate_pdf.shared.document.utils.text_markup import write_formula_mark
from translate_pdf.text2pdf.model.document_block import DocumentBlock
from translate_pdf.text2pdf.model.document_fit import DocumentFit
from translate_pdf.text2pdf.model.font_asset import FontAsset
from translate_pdf.text2pdf.model.text2pdf_config import Text2PdfConfig
from translate_pdf.text2pdf.utils import document_rendering
from translate_pdf.text2pdf.utils.document_rendering import render_document_page
from translate_pdf.text2pdf.utils.document_story import document_archive
from translate_pdf.translate.model.metadata import (
    TextTranslationMetadata,
    TranslatedPageMetadata,
    TranslatedTextMetadata,
)

FONT_PATH = (
    Path(__file__).resolve().parents[4]
    / "src"
    / "translate_pdf"
    / "fonts"
    / "Noto Sans"
    / "NotoSans-Variable.ttf"
)
HEADING = "Introduction"
BODY = "The quick brown fox jumps over the lazy dog and keeps running far away."
HEADING_BOX = (50.0, 60.0, 250.0, 78.0)
BODY_BOX = (50.0, 100.0, 350.0, 135.0)


def _scene() -> tuple[pymupdf.Page, PageMetadata]:
    page = pymupdf.open().new_page(width=400, height=300)
    page.insert_text((50, 72), HEADING, fontname="hebo", fontsize=14)
    page.insert_textbox(
        pymupdf.Rect(50, 100, 350, 140), BODY, fontname="helv", fontsize=10
    )
    boxes = [
        LayoutBox(TextRegionKind.HEADING, HEADING_BOX),
        LayoutBox(TextRegionKind.PARAGRAPH, BODY_BOX),
    ]
    result = read_document_page(page, boxes)
    return page, PageMetadata(result.page_number, result.metadata)


def _translated(ocr_page: PageMetadata, *texts: str) -> TranslatedPageMetadata:
    return TranslatedPageMetadata(
        ocr_page.page,
        [
            TranslatedTextMetadata(
                TextTranslationMetadata(span.text, text),
                span.font_family,
                span.font_size,
                span.bounding_box,
            )
            for span, text in zip(ocr_page.text, texts, strict=True)
        ],
    )


def _text(page: pymupdf.Page) -> str:
    return " ".join(page.get_text().split())


def test_translations_replace_the_source_text_block_by_block() -> None:
    page, ocr_page = _scene()
    translated = _translated(ocr_page, "Introduccion", "El veloz zorro marron salta.")

    plan = render_document_page(page, ocr_page, translated, Text2PdfConfig(), ())

    text = _text(page)
    assert "Introduccion" in text
    assert "El veloz zorro marron salta." in text
    assert HEADING not in text
    assert "quick brown fox" not in text
    assert plan["layout_source"] == "document_blocks"
    assert plan["requested_placements"] == []
    assert plan["fallbacks"] == []
    placements = plan["placements"]
    assert isinstance(placements, list)
    assert [item["span_ids"] for item in placements] == [[0], [1]]
    assert all(item["placement_mode"] == "document_block" for item in placements)
    heading_placement = placements[0]
    assert heading_placement["preferred_font_size"] == 14
    assert heading_placement["style"]["bold"] is True
    assert heading_placement["style"]["family"] == "sans-serif"
    assert heading_placement["font_size"] <= 14
    box = heading_placement["bounding_box"]
    assert box["x"] == 50 and box["y"] == pytest.approx(62, abs=1)


def test_unchanged_empty_and_untranslatable_blocks_keep_their_source() -> None:
    page, ocr_page = _scene()
    spans = [replace(ocr_page.text[0], kind=TextRegionKind.FORMULA), ocr_page.text[1]]
    ocr_page = replace(ocr_page, text=spans)
    translated = _translated(ocr_page, "Formula translation", "  ")

    plan = render_document_page(page, ocr_page, translated, Text2PdfConfig(), ())

    assert plan["placements"] == []
    assert HEADING in _text(page)
    assert "quick brown fox" in _text(page)


def test_a_translation_equal_to_its_source_is_redrawn_only_when_asked() -> None:
    page, ocr_page = _scene()
    same = _translated(ocr_page, HEADING + " ", " ".join(BODY.split()))

    kept = render_document_page(page, ocr_page, same, Text2PdfConfig(), ())
    assert kept["placements"] == []

    page, ocr_page = _scene()
    redrawn = render_document_page(
        page, ocr_page, same, Text2PdfConfig(redraw_unchanged=True), ()
    )
    redrawn_placements = redrawn["placements"]
    assert isinstance(redrawn_placements, list)
    assert len(redrawn_placements) == 2


def test_a_translation_that_does_not_fit_keeps_its_source_page(
    caplog: pytest.LogCaptureFixture,
) -> None:
    page, ocr_page = _scene()
    translated = _translated(ocr_page, "Introduccion", "palabra " * 600)

    with caplog.at_level(logging.WARNING):
        plan = render_document_page(page, ocr_page, translated, Text2PdfConfig(), ())

    assert plan["fallbacks"] == [{"span_ids": [1], "mode": "source_preserved"}]
    placements = plan["placements"]
    assert isinstance(placements, list) and len(placements) == 1
    assert "quick brown fox" in _text(page)
    assert "Introduccion" in _text(page)
    assert "did not fit" in caplog.text
    # The log names the page and block, never the text.
    assert "palabra" not in caplog.text and "quick" not in caplog.text


def test_a_page_with_nothing_to_replace_is_not_touched() -> None:
    page, ocr_page = _scene()
    before = page.get_text()

    plan = render_document_page(
        page, replace(ocr_page, text=[]), TranslatedPageMetadata(1, []), Text2PdfConfig(), ()
    )

    assert plan["placements"] == []
    assert page.get_text() == before


def test_a_rotated_page_is_turned_upright_first() -> None:
    page, ocr_page = _scene()
    page.set_rotation(90)
    translated = _translated(ocr_page, "Introduccion", "Hola")

    render_document_page(page, ocr_page, translated, Text2PdfConfig(), ())

    assert page.rotation == 0


def test_a_configured_font_family_sets_the_translations() -> None:
    page, ocr_page = _scene()
    font = FontAsset("Noto Sans", "Regular", FONT_PATH, ImageFont.truetype(FONT_PATH, 20))
    translated = _translated(ocr_page, "Introduccion", "Hola amigos")

    render_document_page(
        page, ocr_page, translated, Text2PdfConfig(font_family="noto sans"), (font,)
    )

    names = {font_name for _, _, _, font_name, *_ in page.get_fonts()}
    assert any("Noto" in name for name in names)
    assert "Hola amigos" in _text(page)


def test_a_configured_size_and_text_color_apply_when_style_is_not_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page, ocr_page = _scene()
    erased: list[list[BoundingBox]] = []
    monkeypatch.setattr(
        document_rendering,
        "erase_lettering_regions",
        lambda target, regions, config: erased.append(regions),
    )
    translated = _translated(ocr_page, "Introduccion", "Hola")

    plan = render_document_page(
        page,
        ocr_page,
        translated,
        Text2PdfConfig(preserve_style=False, font_size=9, text_color="#ff0000"),
        (),
    )

    assert len(erased) == 1
    assert [(box.x, box.y) for box in erased[0]] == [(50, pytest.approx(62, abs=1)), (50, pytest.approx(103.5, abs=1))]
    placements = plan["placements"]
    assert isinstance(placements, list)
    assert all(item["preferred_font_size"] == 9 for item in placements)
    assert all(item["style"]["color"] == "#ff0000" for item in placements)
    span = page.get_text("dict")["blocks"][-1]["lines"][0]["spans"][0]
    assert span["color"] == 0xFF0000


def test_a_scanned_page_is_erased_by_region_instead_of_by_glyph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = pymupdf.open().new_page(width=400, height=300)
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
    pixmap.clear_with(255)
    page.insert_image(page.rect, pixmap=pixmap)
    span = TextMetadata(
        "Scanned words", None, "12px", BoundingBox(50, 60, 200, 14),
        TextRegionKind.PARAGRAPH,
    )
    ocr_page = PageMetadata(1, [span])
    erased: list[list[BoundingBox]] = []
    monkeypatch.setattr(
        document_rendering,
        "erase_lettering_regions",
        lambda target, regions, config: erased.append(regions),
    )

    plan = render_document_page(
        page, ocr_page, _translated(ocr_page, "Palabras"), Text2PdfConfig(), ()
    )

    assert erased == [[BoundingBox(50, 60, 200, 14)]]
    assert "Palabras" in _text(page)
    placements = plan["placements"]
    assert isinstance(placements, list) and len(placements) == 1


def test_inline_formulas_are_copied_from_the_source_into_the_translation() -> None:
    page, ocr_page = _scene()
    page.draw_rect(pymupdf.Rect(60, 200, 80, 215), fill=(1, 0, 0), color=None)
    mark = write_formula_mark(FormulaMark((60.0, 200.0, 80.0, 215.0), 212.0, "x"))
    translated = _translated(ocr_page, "Introduccion", f"El zorro {mark} salta")

    render_document_page(page, ocr_page, translated, Text2PdfConfig(), ())

    pixmap = page.get_pixmap(clip=pymupdf.Rect(50, 95, 350, 140), alpha=False)
    samples = pixmap.samples_mv.cast("B")
    red = sum(
        1
        for index in range(0, len(samples), 3)
        if samples[index] > 200 and samples[index + 1] < 60 and samples[index + 2] < 60
    )
    assert red > 50
    assert "El zorro" in _text(page) and "salta" in _text(page)


def _fragment(x: float, y: float, size: float = 10.0) -> TextFragment:
    return TextFragment("text", "Times-Roman", size, (x, y, x + 10, y + 10), y + 8, 0)


def test_a_run_belongs_to_the_smallest_block_around_its_middle() -> None:
    boxes = [(0.0, 0.0, 200.0, 200.0), (40.0, 40.0, 80.0, 60.0)]
    inside, outside, edge = _fragment(50, 45), _fragment(150, 150), _fragment(300, 300)
    near_edge = _fragment(39.0, 45)

    owners = document_rendering._fragment_owners([inside, outside, edge, near_edge], boxes)

    assert owners == {1: [inside, near_edge], 0: [outside]}


def _block(
    kind: TextRegionKind | None,
    *,
    alignment: str = "left",
    rows: int = 1,
    size: float = 10.0,
    span_id: int = 0,
) -> DocumentBlock:
    return DocumentBlock(
        span_id, kind, "text", (0.0, 0.0, 100.0, 12.0), 8.0, rows, size, 1.2,
        "serif", False, False, "#000000", alignment,
    )


def test_short_paragraphs_are_justified_when_the_long_ones_are() -> None:
    long_justified = [_block(TextRegionKind.PARAGRAPH, alignment="justify", rows=5) for _ in range(3)]
    short = _block(TextRegionKind.PARAGRAPH, rows=1)
    title = _block(TextRegionKind.TITLE, rows=1)
    centered = _block(TextRegionKind.PARAGRAPH, alignment="center", rows=1)

    result = document_rendering._justify_short_blocks(
        [*long_justified, short, title, centered]
    )

    assert result[3].alignment == "justify"
    assert result[4].alignment == "left"
    assert result[5].alignment == "center"


def test_short_paragraphs_stay_left_when_the_long_ones_are_not_justified() -> None:
    blocks = [
        _block(TextRegionKind.PARAGRAPH, alignment="justify", rows=5),
        _block(TextRegionKind.PARAGRAPH, alignment="left", rows=5),
        _block(TextRegionKind.PARAGRAPH, rows=1),
    ]

    assert document_rendering._justify_short_blocks(blocks) == blocks


def test_blocks_printed_in_one_size_are_given_one_size_again() -> None:
    archive = document_archive(())
    fitted = [
        (_block(TextRegionKind.PARAGRAPH, span_id=0), DocumentFit((0, 0, 100, 40), 0.9, 1.2)),
        (_block(TextRegionKind.LIST_ITEM, span_id=1), DocumentFit((0, 0, 100, 40), 1.0, 1.2)),
        (_block(None, span_id=2), DocumentFit((0, 0, 100, 40), 0.7, 1.2)),
        (_block(TextRegionKind.TITLE, size=20, span_id=3), DocumentFit((0, 0, 100, 40), 1.0, 1.2)),
    ]

    shared = document_rendering._share_scales(fitted, archive, ())

    body_scales = [fit.scale for block, fit in shared if block.span_id in {0, 1, 2}]
    # Body text shares the median scale less 10%, with a little tolerance; a text
    # that already needed less keeps it.
    assert body_scales == pytest.approx([0.81 * 1.04, 0.81 * 1.04, 0.7])
    assert shared[3][1].scale == 1.0
    assert [block.span_id for block, _ in shared] == [0, 1, 2, 3]


def test_smaller_text_may_use_a_wider_row_pitch_when_it_fits() -> None:
    archive = document_archive(())
    block = DocumentBlock(
        0, TextRegionKind.PARAGRAPH, "Short", (0.0, 0.0, 300.0, 40.0), 8.0, 1, 10.0,
        1.3, "serif", False, False, "#000000", "left",
    )
    fitted = [(block, DocumentFit((0.0, 0.0, 300.0, 40.0), 0.8, 1.05))]

    ((_, fit),) = document_rendering._share_scales(fitted, archive, ())

    assert fit.line_height == 1.3
    assert fit.scale == 0.8


def test_size_groups_separate_body_text_from_other_kinds_by_size() -> None:
    assert document_rendering._size_group(_block(None)) == ("body", 10)
    assert document_rendering._size_group(_block(TextRegionKind.LIST_ITEM, size=10.4)) == ("body", 10)
    assert document_rendering._size_group(_block(TextRegionKind.CAPTION, size=8)) == ("caption", 8)
