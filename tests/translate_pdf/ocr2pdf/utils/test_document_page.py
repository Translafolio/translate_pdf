import pymupdf

from translate_pdf.ocr2pdf.model.layout_box import LayoutBox
from translate_pdf.ocr2pdf.model.metadata import TextSpan
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils.document_page import (
    has_own_text,
    read_document_page,
)

LONG_TEXT = "A sentence of ordinary words for the page to hold. " * 4


def _page() -> pymupdf.Page:
    return pymupdf.open().new_page(width=300, height=400)


def _write(page: pymupdf.Page, text: str) -> None:
    page.insert_textbox(
        pymupdf.Rect(20, 20, 280, 200), text, fontname="helv", fontsize=10
    )


def _draw_picture(page: pymupdf.Page, rect: pymupdf.Rect) -> None:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
    pixmap.clear_with(200)
    page.insert_image(rect, pixmap=pixmap)


def test_a_page_without_text_has_none_of_its_own() -> None:
    assert not has_own_text(_page())


def test_a_page_with_plenty_of_text_has_its_own() -> None:
    page = _page()
    _write(page, LONG_TEXT)

    assert has_own_text(page)


def test_a_page_with_plenty_of_text_has_its_own_even_under_a_picture() -> None:
    page = _page()
    _draw_picture(page, page.rect)
    _write(page, LONG_TEXT)

    assert has_own_text(page)


def test_a_stamp_on_a_scanned_page_is_not_text_of_its_own() -> None:
    page = _page()
    _draw_picture(page, page.rect)
    _write(page, "Page 7")

    assert not has_own_text(page)


def test_a_little_text_beside_a_small_picture_is_text_of_its_own() -> None:
    page = _page()
    _draw_picture(page, pymupdf.Rect(200, 300, 260, 360))
    _write(page, "Page 7")

    assert has_own_text(page)


def test_a_little_text_on_a_page_without_pictures_is_text_of_its_own() -> None:
    page = _page()
    _write(page, "Page 7")

    assert has_own_text(page)


def test_read_document_page_reads_the_pages_own_text_inside_layout_boxes() -> None:
    page = _page()
    page.insert_text((30, 50), "Heading", fontname="hebo", fontsize=14)
    page.insert_text((30, 100), "Body text.", fontname="helv", fontsize=10)
    boxes = [
        LayoutBox(TextRegionKind.TITLE, (20.0, 30.0, 200.0, 60.0)),
        LayoutBox(TextRegionKind.PARAGRAPH, (20.0, 85.0, 200.0, 110.0)),
    ]

    result = read_document_page(page, boxes)

    assert result.page_number == 1
    assert result.text == "Heading\nBody text.\n"
    assert not result.ocr_attempted
    assert [block.kind for block in result.metadata] == [
        TextRegionKind.TITLE,
        TextRegionKind.PARAGRAPH,
    ]


def test_read_document_page_reads_recognized_lines_when_given() -> None:
    page = _page()
    page.insert_text((30, 50), "Ignored native text", fontname="helv", fontsize=10)
    recognized: list[list[TextSpan]] = [
        [{"text": "Recognized line", "font": "ocr", "size": 10.0, "bbox": (10, 10, 90, 20)}]
    ]
    boxes = [LayoutBox(TextRegionKind.PARAGRAPH, (0.0, 0.0, 200.0, 40.0))]

    result = read_document_page(page, boxes, recognized)

    assert result.text == "Recognized line\n"
    assert result.ocr_attempted


def test_read_document_page_numbers_the_page_from_one() -> None:
    document = pymupdf.open()
    document.new_page()
    page = document.new_page()

    result = read_document_page(page, [], [])

    assert result.page_number == 2
    assert result.text == ""
    assert result.metadata == []
    assert result.ocr_attempted
