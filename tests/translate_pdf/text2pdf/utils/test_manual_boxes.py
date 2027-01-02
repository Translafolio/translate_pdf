from dataclasses import replace

import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.text2pdf.model.manual_box import ManualBox
from translate_pdf.text2pdf.utils import manual_boxes
from translate_pdf.translate.model.metadata import (
    TextTranslationMetadata,
    TranslatedPageMetadata,
    TranslatedTextMetadata,
)

_BOUNDS = BoundingBox(12, 12, 70, 24)
_SOURCE = PageMetadata(1, [TextMetadata("Source", None, "12pt", _BOUNDS)])
_TRANSLATION = TranslatedPageMetadata(
    1, [TranslatedTextMetadata(TextTranslationMetadata("Source", "Translation"), None, "12pt", _BOUNDS)]
)
_NEW_BOX = ManualBox(None, _BOUNDS, "New text", "#804020", 0.25, 1, 12, "")


def test_new_box_leaves_automatic_layout_spans_in_place() -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=120, height=60)
        source, translated = manual_boxes.reserve_boxes(page, _SOURCE, _TRANSLATION, [_NEW_BOX])

    assert source is _SOURCE
    assert translated is _TRANSLATION


def test_show_original_reserves_the_span_without_erasing_it() -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=120, height=60)
        page.insert_text((14, 28), "Source")
        shown = replace(_NEW_BOX, index=0, show_original=True)

        source, translated = manual_boxes.reserve_boxes(page, _SOURCE, _TRANSLATION, [shown])

        assert source.text == translated.text == []
        assert page.get_text().strip() == "Source"


@pytest.mark.parametrize("with_hidden_ocr", [False, True])
def test_scanned_replacement_inpaints_and_removes_hidden_ocr(
    monkeypatch: pytest.MonkeyPatch, with_hidden_ocr: bool
) -> None:
    regions: list[BoundingBox] = []
    monkeypatch.setattr(
        manual_boxes, "inpaint_scanned_lettering", lambda page, bounds: regions.extend(bounds) or []
    )
    with pymupdf.open() as document:
        page = document.new_page(width=120, height=60)
        image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 120, 60), False)
        image.clear_with(255)
        page.insert_image(page.rect, pixmap=image)
        if with_hidden_ocr:
            page.insert_text((14, 28), "Source", render_mode=3)
            assert page.get_text().strip() == "Source"
        moved = replace(_NEW_BOX, index=0, bounds=BoundingBox(45, 28, 70, 24))

        source, translated = manual_boxes.reserve_boxes(page, _SOURCE, _TRANSLATION, [moved])

        assert source.text == translated.text == []
        assert page.get_text() == ""
        assert len(page.get_images()) == 1
        assert regions == [_BOUNDS]


def test_manual_box_clips_backing_on_rotated_page_and_honors_opacity() -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=120, height=95)
        page.set_rotation(90)
        boxes = [
            replace(_NEW_BOX, bounds=BoundingBox(80, 10, 70, 30), text_opacity=0),
            replace(
                _NEW_BOX,
                bounds=BoundingBox(10, 44, 110, 40),
                text="Literal <tag> text",
                background_opacity=0,
                font_family="Helvetica-Oblique",
            ),
        ]

        manual_boxes.draw_boxes(page, boxes)

        assert page.get_text().strip() == "Literal <tag> text"
        [backing] = page.get_drawings()
        assert backing["rect"] == pymupdf.Rect(80, 10, 120, 40)
        assert backing["fill"] == pytest.approx((128 / 255, 64 / 255, 32 / 255))
        assert backing["fill_opacity"] == pytest.approx(0.25)


def test_manual_box_outside_page_fails() -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=120, height=60)
        outside = replace(_NEW_BOX, bounds=BoundingBox(130, 10, 20, 20))

        with pytest.raises(ValueError, match="Text box outside the page"):
            manual_boxes.draw_boxes(page, [outside])


def test_manual_box_reports_fit_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pymupdf.Page, "insert_htmlbox", lambda *args, **kwargs: (-1, 1))
    with pymupdf.open() as document:
        page = document.new_page(width=120, height=60)

        with pytest.raises(ValueError, match="Unable to fit text inside the box"):
            manual_boxes.draw_boxes(page, [_NEW_BOX])
