import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.text2pdf.utils.dash_strokes import cover_dash_strokes


def _page() -> pymupdf.Page:
    return pymupdf.open().new_page(width=200, height=200)


def _span(text: str, box: BoundingBox) -> TextMetadata:
    return TextMetadata(text, None, "10px", box)


def _stretched(page: pymupdf.Page, *spans: TextMetadata) -> list[BoundingBox]:
    result = cover_dash_strokes(page, PageMetadata(1, list(spans)))
    return [span.bounding_box for span in result.text]


def _stroke(
    page: pymupdf.Page, start: tuple[float, float], end: tuple[float, float]
) -> None:
    page.draw_line(start, end, width=2)


def test_a_page_without_dashes_at_the_end_of_lines_is_returned_as_it_is() -> None:
    ocr_page = PageMetadata(1, [_span("Hello", BoundingBox(50, 50, 20, 60))])

    assert cover_dash_strokes(_page(), ocr_page) is ocr_page


@pytest.mark.parametrize("text", ["えっ――", "えっ—", "えっ…… ", "えっ――……", "えっー", "Well~"])
def test_the_dashes_that_end_a_line_are_recognised(text: str) -> None:
    page = _page()
    _stroke(page, (60, 112), (60, 150))
    box = BoundingBox(55, 50, 10, 60)

    (stretched,) = _stretched(page, _span(text, box))

    assert stretched.height > box.height


def test_a_column_grows_down_to_the_end_of_the_dash_that_leaves_it() -> None:
    page = _page()
    _stroke(page, (60, 108), (60, 150))
    box = BoundingBox(55, 50, 10, 60)

    (stretched,) = _stretched(page, _span("えっ――", box))

    assert (stretched.x, stretched.y, stretched.width) == (55, 50, 10)
    assert stretched.y + stretched.height == pytest.approx(150, abs=1.5)


def test_a_row_grows_along_the_dash_that_leaves_it() -> None:
    page = _page()
    _stroke(page, (92, 56), (140, 56))
    box = BoundingBox(30, 50, 60, 12)

    (stretched,) = _stretched(page, _span("えっ――", box))

    assert (stretched.y, stretched.height, stretched.x) == (50, 12, 30)
    assert stretched.x + stretched.width == pytest.approx(140, abs=1.5)


def test_dots_that_follow_the_dash_are_covered_too() -> None:
    page = _page()
    _stroke(page, (60, 108), (60, 140))
    page.draw_circle((60, 144.5), 1, fill=(0, 0, 0), color=None)
    box = BoundingBox(55, 50, 10, 60)

    (stretched,) = _stretched(page, _span("えっ――……", box))

    assert stretched.y + stretched.height == pytest.approx(145.5, abs=1.5)


def test_a_box_without_ink_after_it_keeps_its_size() -> None:
    box = BoundingBox(55, 50, 10, 60)

    assert _stretched(_page(), _span("えっ――", box)) == [box]


def test_a_box_beyond_the_page_keeps_its_size() -> None:
    box = BoundingBox(500, 50, 10, 60)

    assert _stretched(_page(), _span("えっ――", box)) == [box]


def test_strokes_that_cross_the_whole_search_area_are_not_dashes() -> None:
    page = _page()
    # A panel border across the box and a thick blot are not the end of a dash.
    _stroke(page, (50, 120), (80, 120))
    page.draw_rect(pymupdf.Rect(56, 112, 66, 125), fill=(0, 0, 0), color=None)
    box = BoundingBox(55, 50, 10, 60)

    assert _stretched(page, _span("えっ――", box)) == [box]


def test_a_dash_starting_far_below_the_box_is_not_its_dash() -> None:
    page = _page()
    _stroke(page, (60, 140), (60, 170))
    box = BoundingBox(55, 50, 10, 60)

    assert _stretched(page, _span("えっ――", box)) == [box]


def test_a_dash_shorter_than_it_is_wide_is_not_a_dash() -> None:
    page = _page()
    page.draw_rect(pymupdf.Rect(58, 112, 62, 114), fill=(0, 0, 0), color=None)
    box = BoundingBox(55, 50, 10, 60)

    assert _stretched(page, _span("えっ――", box)) == [box]


def test_a_box_does_not_grow_into_another_text() -> None:
    page = _page()
    _stroke(page, (60, 108), (60, 150))
    box = BoundingBox(55, 50, 10, 60)
    neighbour = _span("Other", BoundingBox(52, 130, 20, 10))

    result = _stretched(page, _span("えっ――", box), neighbour)

    assert result == [box, neighbour.bounding_box]


def test_only_the_spans_that_end_in_a_dash_change() -> None:
    page = _page()
    _stroke(page, (60, 108), (60, 150))
    plain = _span("Plain", BoundingBox(120, 50, 10, 60))
    dashed = _span("えっ――", BoundingBox(55, 50, 10, 60))

    plain_after, dashed_after = _stretched(page, plain, dashed)

    assert plain_after == plain.bounding_box
    assert dashed_after.height > dashed.bounding_box.height
