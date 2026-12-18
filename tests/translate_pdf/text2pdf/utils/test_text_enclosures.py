from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox
from translate_pdf.text2pdf.model.layout_placement import LayoutPlacement
from translate_pdf.text2pdf.utils import text_enclosures


def _placement(
    box: BoundingBox | None = None,
    erase: BoundingBox | None = None,
    *,
    rotation: int = 0,
) -> LayoutPlacement:
    if box is None:
        box = BoundingBox(35, 35, 30, 30)
    if erase is None:
        erase = BoundingBox(50, 50, 10, 5)
    return LayoutPlacement(
        (0,),
        box,
        (erase,),
        0,
        10,
        "#000000",
        "#f0f0f0",
        "center",
        False,
        False,
        rotation,
    )


class Pixmap:
    def __init__(self, pixels: np.ndarray) -> None:
        self.width = pixels.shape[1]
        self.height = pixels.shape[0]
        self.samples_mv = memoryview(pixels.astype(np.uint8).tobytes())
        self.x = 0
        self.y = 0


def _pixels() -> np.ndarray:
    pixels = np.zeros((200, 200, 3), dtype=np.uint8)
    pixels[30:170, 30:170] = 240
    return pixels


def test_background_pixmap_uses_current_page_when_there_is_no_native_text() -> None:
    pixmap = object()
    calls: list[dict[str, object]] = []
    page = SimpleNamespace(
        get_texttrace=list,
        get_pixmap=lambda **kwargs: calls.append(kwargs) or pixmap,
    )

    assert text_enclosures._background_pixmap(page, [], pymupdf.Matrix(2, 2)) is pixmap
    assert calls[0]["alpha"] is False
    assert calls[0]["annots"] is False


def test_background_pixmap_redacts_native_text_on_a_scratch_copy() -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=100, height=100)
        page.insert_text((30, 40), "source")
        placement = _placement()
        pixmap = text_enclosures._background_pixmap(
            page, [placement], pymupdf.Matrix(1, 1)
        )
        assert pixmap.width > 0
        assert page.get_text().strip() == "source"


def test_interior_finds_a_closed_component_and_rejects_ambiguous_regions() -> None:
    pixels = np.zeros((20, 20, 3), dtype=np.uint8)
    pixels[3:17, 3:17] = 240
    found = text_enclosures._interior(
        pixels, [pymupdf.IRect(7, 7, 10, 10)], "#f0f0f0"
    )
    assert found is not None
    bounds, clear = found
    assert bounds == pymupdf.IRect(3, 3, 17, 17)
    assert clear[4:7, 4:7].all()

    assert text_enclosures._interior(
        pixels, [pymupdf.IRect(0, 0, 2, 2)], "#f0f0f0"
    ) is None
    assert text_enclosures._interior(
        np.full_like(pixels, 240), [pymupdf.IRect(7, 7, 10, 10)], "#f0f0f0"
    ) is None
    assert text_enclosures._interior(
        pixels, [pymupdf.IRect(0, 7, 7, 10)], "#f0f0f0"
    ) is None
    assert text_enclosures._interior(
        pixels, [pymupdf.IRect(30, 30, 33, 33)], "#f0f0f0"
    ) is None
    assert text_enclosures._interior(
        pixels, [pymupdf.IRect(7, 7, 7, 10)], "#f0f0f0"
    ) is None


def test_centered_enclosure_rectangles_respect_clearance_and_rotation() -> None:
    clear = np.ones((100, 160), dtype=np.uint8)
    normal = text_enclosures._centered_rectangles(clear, 2, 0)
    sideways = text_enclosures._centered_rectangles(clear, 2, 90)
    assert normal
    assert sideways
    assert all(rect.width > rect.height for rect in normal)
    assert sideways == normal
    assert text_enclosures._centered_rectangles(np.zeros((1, 1), dtype=np.uint8), 1, 0) == []
    pinched = np.ones((100, 100), dtype=np.uint8)
    pinched[:, 49:51] = 0
    assert text_enclosures._centered_rectangles(pinched, 1, 0) == []


def test_enclosed_boxes_handles_empty_windows_missing_interiors_overlaps_and_success(
    monkeypatch,
) -> None:
    page = SimpleNamespace(rect=pymupdf.Rect(0, 0, 100, 100))
    pixmap = Pixmap(_pixels())
    monkeypatch.setattr(text_enclosures, "_background_pixmap", lambda *args: pixmap)

    outside = _placement(
        box=BoundingBox(500, 500, 1, 1), erase=BoundingBox(500, 500, 1, 1)
    )
    assert text_enclosures.enclosed_text_boxes(page, [outside]) == {}
    outside_erase = _placement(erase=BoundingBox(500, 500, 1, 1))
    assert text_enclosures.enclosed_text_boxes(page, [outside_erase]) == {}

    monkeypatch.setattr(text_enclosures, "_interior", lambda *args: None)
    assert text_enclosures.enclosed_text_boxes(page, [_placement()]) == {}

    monkeypatch.setattr(
        text_enclosures,
        "_interior",
        lambda crop, regions, color: (
            pymupdf.IRect(10, 10, 110, 110),
            np.ones((100, 100), dtype=np.uint8),
        ),
    )
    first = _placement()
    second = _placement(erase=BoundingBox(50, 50, 10, 5))
    second = LayoutPlacement(
        (1,), second.bounding_box, (BoundingBox(50, 50, 10, 5),), 0, 10,
        "#000000", "#f0f0f0", "center", False, False, 0,
    )
    assert text_enclosures.enclosed_text_boxes(page, [first, second]) == {}

    result = text_enclosures.enclosed_text_boxes(page, [_placement()])
    assert 0 in result
    assert result[0]


def test_interior_requires_region_fill_and_one_shared_background_component() -> None:
    pixels = np.zeros((30, 30, 3), dtype=np.uint8)
    pixels[3:27, 3:14] = 240
    pixels[3:27, 16:27] = 240
    assert text_enclosures._interior(
        pixels,
        [pymupdf.IRect(6, 8, 10, 12), pymupdf.IRect(18, 8, 22, 12)],
        "#f0f0f0",
    ) is None

    concave = np.zeros((30, 30, 3), dtype=np.uint8)
    concave[3:27, 3:27] = 240
    concave[9:27, 9:27] = 0
    assert text_enclosures._interior(
        concave, [pymupdf.IRect(5, 5, 15, 15)], "#f0f0f0"
    ) is None



def test_a_label_with_several_source_texts_gets_rectangles_around_all_of_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = SimpleNamespace(rect=pymupdf.Rect(0, 0, 100, 100))
    monkeypatch.setattr(
        text_enclosures, "_background_pixmap", lambda *args: Pixmap(_pixels())
    )
    two_sources = replace(
        _placement(),
        erase_regions=(BoundingBox(45, 50, 10, 5), BoundingBox(70, 50, 10, 5)),
    )

    result = text_enclosures.enclosed_text_boxes(page, [two_sources])

    assert result[0]
    # Some rectangle spans from the first source text to the second.
    assert any(box.x <= 45 and box.x + box.width >= 80 for box in result[0])


def _strips(clear: np.ndarray, source: pymupdf.IRect, rotation: int) -> list[pymupdf.IRect]:
    return text_enclosures._source_rectangles(clear, source, 1.0, rotation)


def test_source_rectangles_run_from_the_full_height_to_narrower_strips_around_the_source_text() -> None:
    clear = np.ones((100, 160), dtype=np.uint8)
    source = pymupdf.IRect(60, 40, 100, 60)

    rects = _strips(clear, source, 0)

    assert len(rects) == len(text_enclosures.ENCLOSURE_SOURCE_HEIGHT_FRACTIONS)
    assert all(rect.x0 == 2 and rect.x1 == 158 for rect in rects)
    heights = [rect.height for rect in rects]
    assert heights[0] == source.height
    assert heights == sorted(heights, reverse=True)
    assert all(rect.y0 <= 50 <= rect.y1 for rect in rects)


def test_source_rectangles_of_sideways_text_are_the_transposed_ones() -> None:
    clear = np.ones((100, 160), dtype=np.uint8)
    clear[:, 30] = 0
    source = pymupdf.IRect(60, 40, 100, 60)
    upright = _strips(clear, source, 0)

    sideways = _strips(clear.T.copy(), text_enclosures._transposed(source), 90)

    assert sideways == [text_enclosures._transposed(rect) for rect in upright]
    assert _strips(clear.T.copy(), text_enclosures._transposed(source), 270) == sideways


def test_a_source_strip_stops_at_the_blocked_columns_beside_the_text() -> None:
    safe = np.ones((40, 100), dtype=np.uint8)
    safe[:, 20] = 0
    safe[:, 70] = 0
    source = pymupdf.IRect(40, 15, 60, 25)

    strip = text_enclosures._strip_around(safe, source, 1.0)

    assert strip == pymupdf.IRect(21, 15, 70, 25)


@pytest.mark.parametrize(
    "source",
    [
        pymupdf.IRect(300, 15, 320, 25),
        pymupdf.IRect(40, 20, 60, 20),
        pymupdf.IRect(40, 15, 41, 25),
    ],
)
def test_no_strip_is_made_when_the_source_is_outside_or_flat_or_blocked(
    source: pymupdf.IRect,
) -> None:
    safe = np.ones((40, 100), dtype=np.uint8)
    safe[:, 40] = 0

    assert text_enclosures._strip_around(safe, source, 1.0) is None
