import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.text2pdf.model.layout_placement import LayoutPlacement
from translate_pdf.text2pdf.utils import scanned_bubbles
from translate_pdf.text2pdf.utils.scanned_bubbles import snap_scanned_bubbles

LETTERS = [pymupdf.Rect(160 + index * 20, 144, 168 + index * 20, 156) for index in range(4)]


def _placement(span_id: int, box: BoundingBox) -> LayoutPlacement:
    return LayoutPlacement((span_id,), box, (box,), 0, 10, "#000000", "#ffffff", "center", False, False, 0)


def _ocr(*spans: tuple[str, str, BoundingBox]) -> PageMetadata:
    return PageMetadata(1, [TextMetadata(text, None, size, box) for text, size, box in spans])


def _bubble_page() -> tuple[pymupdf.Document, pymupdf.Page]:
    document = pymupdf.open()
    page = document.new_page(width=400, height=400)
    page.draw_rect(page.rect, color=None, fill=(0.5, 0.5, 0.5))
    page.draw_oval(pymupdf.Rect(120, 100, 280, 200), color=(0, 0, 0), fill=(1, 1, 1), width=2)
    for letter in LETTERS:
        page.draw_rect(letter, color=None, fill=(0, 0, 0))
    # A speck too small to count as lettering.
    page.draw_rect(pymupdf.Rect(150, 170, 150.4, 170.4), color=None, fill=(0, 0, 0))
    return document, page


DRIFTED = BoundingBox(125, 112, 150, 100)


def test_drifted_placement_snaps_to_the_bubble_lettering() -> None:
    document, page = _bubble_page()
    ocr = _ocr(("ABCD", "12px", BoundingBox(160, 160, 80, 14)))

    snapped, corrected = snap_scanned_bubbles(page, [_placement(0, DRIFTED)], ocr)

    erase = snapped[0].erase_regions[0]
    assert erase.y == pytest.approx(142.5, abs=1)
    assert erase.y + erase.height == pytest.approx(157.5, abs=1)
    assert corrected.text[0].bounding_box.y == pytest.approx(144, abs=1)
    box = snapped[0].bounding_box
    assert box.x >= 119 and box.x + box.width <= 281
    assert box.y >= 99 and box.y + box.height <= 201
    document.close()


def test_two_placements_claiming_one_bubble_stay_unchanged() -> None:
    document, page = _bubble_page()
    ocr = _ocr(("AB", "12px", BoundingBox(160, 160, 30, 14)), ("CD", "12px", BoundingBox(200, 160, 30, 14)))
    placements = [_placement(0, DRIFTED), _placement(1, DRIFTED)]

    snapped, corrected = snap_scanned_bubbles(page, placements, ocr)

    assert snapped == placements
    assert corrected == ocr
    document.close()


@pytest.mark.parametrize(
    ("text", "size", "box"),
    [
        ("A" * 40, "12px", DRIFTED),
        ("ABCD", "300px", DRIFTED),
        ("ABCD", "12px", BoundingBox(900, 900, 10, 10)),
    ],
)
def test_lettering_mismatch_or_missing_bubble_keeps_the_placement(
    text: str, size: str, box: BoundingBox
) -> None:
    document, page = _bubble_page()
    placement = _placement(0, box)
    ocr = _ocr((text, size, box))

    assert snap_scanned_bubbles(page, [placement], ocr) == ([placement], ocr)
    document.close()


def _single_region_page(outer: pymupdf.Rect, inner: pymupdf.Rect, *, gray: bool = True) -> pymupdf.Page:
    document = pymupdf.open()
    page = document.new_page(width=400, height=400)
    if gray:
        page.draw_rect(page.rect, color=None, fill=(0.5, 0.5, 0.5))
    page.draw_rect(outer, color=None, fill=(1, 1, 1))
    page.draw_rect(inner, color=None, fill=(0, 0, 0))
    return page


@pytest.mark.parametrize(
    ("outer", "inner", "gray"),
    [
        # Light page background touching the page edge.
        (pymupdf.Rect(0, 0, 400, 400), pymupdf.Rect(190, 190, 200, 200), False),
        # Too large a share of the page.
        (pymupdf.Rect(20, 20, 380, 380), pymupdf.Rect(190, 190, 200, 200), True),
        # Mostly dark inside: light glyphs on a dark band.
        (pymupdf.Rect(180, 180, 220, 210), pymupdf.Rect(183, 183, 217, 207), True),
    ],
)
def test_regions_that_are_not_bubbles_are_rejected(
    outer: pymupdf.Rect, inner: pymupdf.Rect, gray: bool
) -> None:
    page = _single_region_page(outer, inner, gray=gray)
    box = BoundingBox(outer.x0, outer.y0, outer.width, outer.height)
    placement = _placement(0, box)
    ocr = _ocr(("A", "4px", box))

    assert snap_scanned_bubbles(page, [placement], ocr) == ([placement], ocr)
    page.parent.close()


def test_lettering_spread_over_the_whole_region_is_rejected() -> None:
    # Glyphs in opposite corners leave no room around the text: not a bubble.
    page = _single_region_page(pymupdf.Rect(180, 180, 220, 210), pymupdf.Rect(182, 182, 186, 186))
    page.draw_rect(pymupdf.Rect(214, 204, 218, 208), color=None, fill=(0, 0, 0))
    regions = scanned_bubbles._light_regions(page)
    label = int(regions.labels[int(195 * regions.scale), int(195 * regions.scale)])

    assert scanned_bubbles._bubble(regions, label, 2) is None
    page.parent.close()


def test_text_box_ignores_a_planned_box_outside_the_bubble() -> None:
    bubble = scanned_bubbles._Bubble(1, pymupdf.IRect(0, 0, 100, 100), pymupdf.IRect(40, 40, 60, 60))

    box = scanned_bubbles._text_box(bubble, BoundingBox(500, 500, 10, 10), 1.0)

    assert box == BoundingBox(15, 15, 70, 70)


@pytest.mark.parametrize(
    ("value", "size"),
    [("12px", 12.0), (" 9pt ", 9.0), ("big", 0.0), ("-3px", 0.0), ("infpx", 0.0)],
)
def test_font_size_reads_positive_finite_sizes(value: str, size: float) -> None:
    assert scanned_bubbles._font_size(value) == size
