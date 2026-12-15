from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import ImageFont

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.text2pdf.model.font_asset import FontAsset
from translate_pdf.text2pdf.model.layout_placement import LayoutPlacement
from translate_pdf.text2pdf.model.text2pdf_config import Text2PdfConfig
from translate_pdf.text2pdf.utils.measured_layout import (
    _stop_at_borders,
    build_measured_layout,
)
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
COLUMN = BoundingBox(90, 40, 20, 100)


def _font(style: str) -> FontAsset:
    return FontAsset("Noto Sans", style, FONT_PATH, ImageFont.truetype(FONT_PATH, 20))


def _layout(
    boxes: list[BoundingBox],
    *,
    translation: str = "translation",
    kinds: list[TextRegionKind | None] | None = None,
    styles: tuple[str, ...] = ("Regular",),
    config: Text2PdfConfig | None = None,
) -> list[LayoutPlacement]:
    region_kinds = kinds or [None] * len(boxes)
    spans = [
        TextMetadata("原文", None, "14px", box, kind)
        for box, kind in zip(boxes, region_kinds, strict=True)
    ]
    translated = [
        TranslatedTextMetadata(
            TextTranslationMetadata("原文", translation), None, "14px", box
        )
        for box in boxes
    ]
    with pymupdf.open() as document:
        return build_measured_layout(
            document.new_page(width=400, height=300),
            PageMetadata(1, spans),
            TranslatedPageMetadata(1, translated),
            tuple(_font(style) for style in styles),
            config or Text2PdfConfig(),
        )


def _edges(box: BoundingBox) -> tuple[float, float]:
    return box.x, box.x + box.width


def test_widens_a_column_for_horizontal_text_and_erases_only_its_box() -> None:
    (placement,) = _layout([COLUMN])

    assert placement.bounding_box == BoundingBox(55, 40, 90, 100)
    assert placement.erase_regions == (COLUMN,)
    assert placement.span_ids == (0,)


@pytest.mark.parametrize(
    ("box", "translation"),
    [
        pytest.param(BoundingBox(90, 40, 120, 30), "translation", id="wide"),
        pytest.param(COLUMN, "縦書きの訳文", id="non-latin"),
    ],
)
def test_keeps_boxes_that_need_no_widening(box: BoundingBox, translation: str) -> None:
    (placement,) = _layout([box], translation=translation)

    assert placement.bounding_box == box


def test_widened_columns_stop_halfway_to_their_neighbors() -> None:
    placements = _layout(
        [COLUMN, BoundingBox(40, 40, 20, 100), BoundingBox(130, 40, 20, 100)]
    )

    assert _edges(placements[0].bounding_box) == (75, 120)
    assert placements[1].bounding_box.x + placements[1].bounding_box.width == 75
    assert placements[2].bounding_box.x == 120


def test_ignores_boxes_above_or_below_the_column() -> None:
    placements = _layout(
        [COLUMN, BoundingBox(40, 200, 20, 50), BoundingBox(130, 0, 20, 40)]
    )

    assert _edges(placements[0].bounding_box) == (55, 145)


def test_never_narrows_a_column_that_overlaps_its_neighbors() -> None:
    placements = _layout(
        [COLUMN, BoundingBox(80, 40, 20, 100), BoundingBox(100, 40, 20, 100)]
    )

    assert placements[0].bounding_box == COLUMN


def test_widened_column_stays_on_the_page() -> None:
    (placement,) = _layout([BoundingBox(5, 40, 20, 100)])

    assert _edges(placement.bounding_box) == (0, 60)


def test_makes_room_for_text_that_keeps_its_source_lettering() -> None:
    (placement,) = _layout(
        [COLUMN, BoundingBox(130, 40, 20, 100)],
        kinds=[None, TextRegionKind.WATERMARK],
    )

    assert placement.span_ids == (0,)
    assert _edges(placement.bounding_box) == (55, 120)


@pytest.mark.parametrize(
    ("styles", "font_family", "font_index"),
    [
        (("Thin", "Regular"), None, 1),
        (("Thin", "Regular"), "Noto Sans", 0),
        (("Thin", "Light"), None, 0),
    ],
)
def test_prefers_a_regular_font_unless_a_family_is_configured(
    styles: tuple[str, ...], font_family: str | None, font_index: int
) -> None:
    (placement,) = _layout(
        [COLUMN], styles=styles, config=Text2PdfConfig(font_family=font_family)
    )

    assert placement.font_index == font_index


def _paper(*ink_columns: int) -> np.ndarray:
    gray = np.full((600, 800), 255, dtype=np.uint8)
    for column in ink_columns:
        gray[:, column] = 0
    return gray


def test_widened_box_stops_at_borders_on_both_sides() -> None:
    widened = BoundingBox(55, 40, 90, 100)

    stopped = _stop_at_borders(widened, COLUMN, _paper(140, 260), "#ffffff")

    assert stopped == BoundingBox(72, 40, 56, 100)
    assert _stop_at_borders(widened, COLUMN, _paper(), "#ffffff") == widened


def test_border_search_handles_page_edges_and_boxes_off_the_image() -> None:
    at_edge = BoundingBox(0, 40, 60, 100)
    assert _stop_at_borders(at_edge, BoundingBox(5, 40, 20, 100), _paper(), "#ffffff") == at_edge
    right_edge = BoundingBox(340, 40, 60, 100)
    assert _stop_at_borders(
        right_edge, BoundingBox(360, 40, 20, 100), _paper(), "#ffffff"
    ) == right_edge

    below = BoundingBox(55, 1000, 90, 100)
    assert _stop_at_borders(below, COLUMN, _paper(140), "#ffffff") == below
