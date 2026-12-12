import logging

import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.text2pdf.model.layout_placement import LayoutPlacement
from translate_pdf.text2pdf.utils.stray_placements import anchor_stray_placements


def _placement(span_ids: tuple[int, ...], box: BoundingBox, erase: BoundingBox) -> LayoutPlacement:
    return LayoutPlacement(span_ids, box, (erase,), 0, 10, "#000000", "#ffffff", "center", False, False, 0)


def _ocr() -> PageMetadata:
    return PageMetadata(
        3,
        [
            TextMetadata("one", None, "10px", BoundingBox(100, 100, 20, 10)),
            TextMetadata("two", None, "10px", BoundingBox(130, 100, 20, 10)),
        ],
    )


def test_placements_near_their_text_are_kept() -> None:
    near_box = _placement((0,), BoundingBox(90, 90, 40, 30), BoundingBox(500, 500, 5, 5))
    near_erase = _placement((1,), BoundingBox(500, 500, 5, 5), BoundingBox(135, 101, 5, 5))

    assert anchor_stray_placements([near_box, near_erase], _ocr()) == [near_box, near_erase]


def test_placement_far_from_its_text_takes_the_ocr_region(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stray = _placement((0, 1), BoundingBox(400, 400, 50, 20), BoundingBox(400, 400, 50, 20))

    with caplog.at_level(logging.WARNING):
        anchored = anchor_stray_placements([stray], _ocr())

    union = BoundingBox(100, 100, 50, 10)
    assert anchored[0].bounding_box == union
    assert anchored[0].erase_regions == (union,)
    assert "page: 3 span_ids: (0, 1)" in caplog.text
