from dataclasses import asdict
from pathlib import Path

import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.text2pdf.model.constant import (
    DEBUG_LEGEND_TITLE,
    DEBUG_OCR_STEP_LABEL,
    DEBUG_REGION_COLORS,
    DEBUG_TEXT_STEP_LABEL,
)
from translate_pdf.text2pdf.model.layout_placement import LayoutPlacement
from translate_pdf.text2pdf.utils.debug_overlay import draw_debug_overlay

ZOOM = 4
WHITE = (255, 255, 255)


def _span(kind: TextRegionKind | None, x: float, y: float) -> TextMetadata:
    return TextMetadata("text", None, "10px", BoundingBox(x, y, 40, 30), kind)


def _plan(*placements: tuple[tuple[int, ...], BoundingBox]) -> dict[str, object]:
    return {
        "placements": [
            asdict(
                LayoutPlacement(
                    span_ids, box, (), 0, 10.0, "#000000", "#ffffff", "center",
                    False, False, 0,
                )
            )
            for span_ids, box in placements
        ]
    }


def _draw(
    document: pymupdf.Document,
    directory: Path,
    ocr_pages: dict[int, PageMetadata],
    plans: dict[int, dict[str, object]],
) -> None:
    source_pdf = directory / "source.pdf"
    document.save(source_pdf)
    draw_debug_overlay(document, source_pdf, ocr_pages, plans)


def _top_edge_color(page: pymupdf.Page, box: BoundingBox) -> tuple[int, ...]:
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM))
    return tuple(pixmap.pixel(int((box.x + box.width / 2) * ZOOM), int(box.y * ZOOM)))


def _assert_color(
    actual: tuple[int, ...], expected: tuple[float, float, float]
) -> None:
    assert actual == pytest.approx([channel * 255 for channel in expected], abs=2)


def test_ocr_step_outlines_every_box_in_the_color_of_its_kind(tmp_path: Path) -> None:
    kinds: list[TextRegionKind | None] = [*TextRegionKind, None]
    spans = [
        _span(kind, 10 + 50 * (index % 4), 30 + 50 * (index // 4))
        for index, kind in enumerate(kinds)
    ]
    with pymupdf.open() as document:
        document.new_page(width=220, height=140)
        _draw(document, tmp_path, {1: PageMetadata(1, spans)}, {1: _plan()})

        for span in spans:
            _assert_color(
                _top_edge_color(document[0], span.bounding_box),
                DEBUG_REGION_COLORS[span.kind],
            )


def test_text_step_outlines_each_placement_in_the_color_of_its_first_span(
    tmp_path: Path,
) -> None:
    spans = [
        _span(TextRegionKind.DIALOGUE, 10, 30),
        _span(TextRegionKind.SIGN, 10, 70),
    ]
    placed = BoundingBox(100, 30, 40, 30)
    with pymupdf.open() as document:
        document.new_page(width=220, height=140)
        _draw(
            document,
            tmp_path,
            {1: PageMetadata(1, spans)},
            {1: _plan(((1, 0), placed))},
        )

        text_step = document[1]
        _assert_color(
            _top_edge_color(text_step, placed),
            DEBUG_REGION_COLORS[TextRegionKind.SIGN],
        )
        for span in spans:
            assert _top_edge_color(text_step, span.bounding_box) == WHITE


@pytest.mark.parametrize("plan", [_plan(), {"mode": "unchanged"}])
def test_text_step_has_no_boxes_without_placements(
    tmp_path: Path, plan: dict[str, object]
) -> None:
    span = _span(TextRegionKind.DIALOGUE, 10, 30)
    with pymupdf.open() as document:
        document.new_page(width=220, height=140)
        _draw(document, tmp_path, {1: PageMetadata(1, [span])}, {1: plan})

        assert _top_edge_color(document[1], span.bounding_box) == WHITE


def test_duplicates_and_labels_every_ocr_page_in_order(tmp_path: Path) -> None:
    with pymupdf.open() as document:
        for name in ("first", "second", "third"):
            document.new_page(width=300, height=200).insert_text((100, 100), name)
        _draw(
            document,
            tmp_path,
            {3: PageMetadata(3, []), 1: PageMetadata(1, [])},
            {1: _plan(), 3: _plan()},
        )

        texts = [page.get_text().split("\n") for page in document]
        assert [sorted(filter(None, lines)) for lines in texts[:-1]] == [
            sorted(["first", DEBUG_OCR_STEP_LABEL]),
            sorted(["first", DEBUG_TEXT_STEP_LABEL]),
            ["second"],
            sorted(["third", DEBUG_OCR_STEP_LABEL]),
            sorted(["third", DEBUG_TEXT_STEP_LABEL]),
        ]


def test_appends_a_legend_page_naming_every_color(tmp_path: Path) -> None:
    with pymupdf.open() as document:
        document.new_page(width=200, height=100)
        document.new_page(width=600, height=300)
        _draw(document, tmp_path, {1: PageMetadata(1, [])}, {1: _plan()})

        assert document.page_count == 4
        legend = document[-1]
        assert legend.rect.width == 600
        text = legend.get_text()
        for expected in (
            DEBUG_LEGEND_TITLE,
            "dialogue",
            "narration",
            "sound effect",
            "sign",
            "logo",
            "watermark",
            "other",
            "unclassified",
        ):
            assert expected in text
        swatches = [drawing["fill"] for drawing in legend.get_drawings()]
        assert len(swatches) == len(DEBUG_REGION_COLORS)
        for swatch, color in zip(swatches, DEBUG_REGION_COLORS.values(), strict=True):
            assert swatch == pytest.approx(color)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("cropped", [False, True])
def test_places_boxes_and_labels_on_the_displayed_page(
    tmp_path: Path, rotation: int, cropped: bool
) -> None:
    span = _span(TextRegionKind.DIALOGUE, 40, 60)
    with pymupdf.open() as document:
        page = document.new_page(width=600, height=800)
        if cropped:
            page.set_cropbox(pymupdf.Rect(50, 100, 550, 700))
        page.set_rotation(rotation)
        displayed = page.rect

        _draw(
            document,
            tmp_path,
            {1: PageMetadata(1, [span])},
            {1: _plan(((0,), span.bounding_box))},
        )

        for index, label in enumerate((DEBUG_OCR_STEP_LABEL, DEBUG_TEXT_STEP_LABEL)):
            copy = document[index]
            assert copy.rect == displayed
            assert copy.rotation == rotation
            _assert_color(
                _top_edge_color(copy, span.bounding_box),
                DEBUG_REGION_COLORS[TextRegionKind.DIALOGUE],
            )
            assert tuple(copy.get_pixmap().pixel(60, 75)) == WHITE
            (found,) = copy.search_for(label)
            on_screen = found * copy.rotation_matrix
            assert 0 <= on_screen.x0 < on_screen.x1 < 100
            assert 0 <= on_screen.y0 < on_screen.y1 < 30
            assert on_screen.width > on_screen.height
