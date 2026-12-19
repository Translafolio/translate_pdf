import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, TextMetadata
from translate_pdf.ocr2pdf.utils import page_bands
from translate_pdf.ocr2pdf.utils.page_bands import merge_band_spans


def _span(text: str, box: BoundingBox) -> TextMetadata:
    return TextMetadata(text, None, "12px", box)


PAGE = BoundingBox(0, 0, 600, 1500)


def test_page_bands_keeps_square_pages_whole() -> None:
    square = BoundingBox(0, 0, 600, 650)
    assert page_bands.page_bands(square) == (square,)


def test_page_bands_split_the_longer_side_with_overlap() -> None:
    assert page_bands.page_bands(PAGE) == (
        BoundingBox(0, 0, 600, 900),
        BoundingBox(0, 600, 600, 900),
    )
    assert page_bands.page_bands(BoundingBox(10, 20, 1500, 600)) == (
        BoundingBox(10, 20, 900, 600),
        BoundingBox(610, 20, 900, 600),
    )


def test_merge_returns_single_band_spans_unchanged() -> None:
    span = _span("only", BoundingBox(10, 10, 50, 10))
    assert merge_band_spans(PAGE, (PAGE,), [[span]]) == [span]


def test_merge_keeps_whole_copies_and_the_clearer_duplicate() -> None:
    bands = page_bands.page_bands(PAGE)
    top_only = _span("top", BoundingBox(10, 50, 100, 20))
    bottom_only = _span("bottom", BoundingBox(10, 1400, 100, 20))
    # Read by both bands: near band one's cut, far from band two's.
    shared_top = _span("shared line", BoundingBox(10, 850, 200, 20))
    shared_bottom = _span("shared line", BoundingBox(10, 855, 200, 20))
    # Cut by band one's lower edge, whole in band two.
    cut = _span("cut", BoundingBox(300, 880, 100, 20))
    whole = _span("cut whole", BoundingBox(300, 870, 100, 40))
    # Different words near the overlap stay separate.
    other = _span("different", BoundingBox(400, 700, 50, 20))

    merged = merge_band_spans(
        PAGE,
        bands,
        [[top_only, shared_top, cut, other], [shared_bottom, whole, bottom_only]],
    )

    assert merged == [top_only, other, shared_bottom, whole, bottom_only]


def test_merge_matches_drifted_copies_by_text_only_near_the_overlap() -> None:
    bands = page_bands.page_bands(PAGE)
    upper = _span("I found the key", BoundingBox(10, 780, 200, 10))
    lower = _span("I found the key", BoundingBox(10, 850, 200, 10))
    far = _span("I found the key", BoundingBox(10, 100, 200, 10))

    assert merge_band_spans(PAGE, bands, [[upper, far], [lower]]) == [far, lower]


def test_merge_keeps_the_largest_piece_of_text_cut_in_every_band() -> None:
    bands = page_bands.page_bands(PAGE)
    upper = _span("tall", BoundingBox(10, 560, 40, 340))
    lower = _span("tall", BoundingBox(10, 600, 40, 200))
    assert merge_band_spans(PAGE, bands, [[upper], [lower]]) == [upper]
    equal = _span("tall", BoundingBox(10, 600, 40, 340))
    assert merge_band_spans(PAGE, bands, [[upper], [equal]]) == [upper]


def test_merge_breaks_clearance_ties_by_band_order() -> None:
    bands = page_bands.page_bands(PAGE)
    upper = _span("same", BoundingBox(10, 740, 40, 20))
    lower = _span("same", BoundingBox(10, 740, 40, 20))
    assert merge_band_spans(PAGE, bands, [[upper], [lower]]) == [upper]


@pytest.mark.parametrize(
    ("first", "second", "similar"),
    [("I found it", "I found  it", True), ("", "x", False), ("abc", "xyz", False)],
)
def test_similar_text_ignores_spacing_and_empty_text(
    first: str, second: str, similar: bool
) -> None:
    assert page_bands._similar_text(first, second) is similar


def test_boxes_overlap_needs_a_shared_area() -> None:
    assert not page_bands._boxes_overlap(BoundingBox(0, 0, 10, 10), BoundingBox(20, 0, 10, 10))
    assert page_bands._boxes_overlap(BoundingBox(0, 0, 10, 10), BoundingBox(5, 0, 10, 10))


def test_merge_keeps_a_neighbouring_bubble_whose_box_merely_overlaps() -> None:
    bands = page_bands.page_bands(PAGE)
    left = _span("Hello there", BoundingBox(10, 700, 200, 50))
    neighbour = _span("Different words", BoundingBox(10, 720, 200, 50))

    assert merge_band_spans(PAGE, bands, [[left], [neighbour]]) == [left, neighbour]


def test_merge_drops_a_copy_with_the_same_box_even_when_its_text_differs() -> None:
    bands = page_bands.page_bands(PAGE)
    clearer = _span("Hello there", BoundingBox(10, 700, 200, 50))
    misread = _span("Jello wurld", BoundingBox(10, 700, 200, 50))

    assert merge_band_spans(PAGE, bands, [[clearer], [misread]]) == [clearer]


def test_merge_cuts_leading_lines_that_are_pieces_of_a_neighbour_read_whole() -> None:
    bands = page_bands.page_bands(PAGE)
    whole = _span("Hello there", BoundingBox(10, 620, 200, 40))
    cut = _span("Hello there\nReal bubble", BoundingBox(10, 605, 200, 100))

    merged = merge_band_spans(PAGE, bands, [[whole], [cut]])

    assert [span.text for span in merged] == ["Hello there", "Real bubble"]
    assert merged[1].bounding_box == cut.bounding_box


def test_merge_cuts_trailing_lines_that_are_pieces_of_a_neighbour_read_whole() -> None:
    bands = page_bands.page_bands(PAGE)
    cut = _span("Real bubble\nLast words", BoundingBox(10, 800, 200, 100))
    whole = _span("Last words", BoundingBox(10, 850, 200, 40))

    merged = merge_band_spans(PAGE, bands, [[cut], [whole]])

    assert [span.text for span in merged] == ["Real bubble", "Last words"]


def test_merge_keeps_every_line_when_a_cut_text_is_only_one_line() -> None:
    bands = page_bands.page_bands(PAGE)
    whole = _span("Hello there", BoundingBox(10, 620, 200, 40))
    cut = _span("Hello there", BoundingBox(10, 610, 200, 20))

    merged = merge_band_spans(PAGE, bands, [[whole], [cut]])

    assert merged == [whole]


def test_merge_leaves_a_cut_text_alone_when_the_whole_one_is_elsewhere() -> None:
    bands = page_bands.page_bands(PAGE)
    elsewhere = _span("Elsewhere", BoundingBox(10, 300, 200, 40))
    cut = _span("Hello there\nReal bubble", BoundingBox(10, 605, 200, 50))

    merged = merge_band_spans(PAGE, bands, [[elsewhere], [cut]])

    assert merged == [elsewhere, cut]


def test_merge_drops_a_cut_text_that_is_wholly_inside_a_neighbouring_read() -> None:
    bands = page_bands.page_bands(PAGE)
    whole = _span("Hello there", BoundingBox(10, 700, 200, 100))
    remains = _span("there", BoundingBox(10, 605, 200, 100))

    assert merge_band_spans(PAGE, bands, [[whole], [remains]]) == [whole]


def test_merge_drops_a_cut_copy_made_only_of_marks() -> None:
    bands = page_bands.page_bands(PAGE)
    whole = _span("Wow really", BoundingBox(10, 610, 200, 100))
    marks = _span("!!", BoundingBox(10, 605, 50, 30))

    assert merge_band_spans(PAGE, bands, [[whole], [marks]]) == [whole]


def test_merge_keeps_marks_that_no_band_edge_cut() -> None:
    bands = page_bands.page_bands(PAGE)
    whole = _span("Wow really", BoundingBox(10, 690, 200, 100))
    marks = _span("!!", BoundingBox(10, 700, 50, 30))

    assert merge_band_spans(PAGE, bands, [[whole], [marks]]) == [whole, marks]


def test_merge_ignores_better_copies_that_were_themselves_left_out() -> None:
    bands = page_bands.page_bands(PAGE)
    far = _span("Other", BoundingBox(10, 300, 100, 20))
    left_out = _span("Same", BoundingBox(10, 745, 100, 20))
    standing_for_it = _span("Same", BoundingBox(10, 750, 100, 20))
    cut = _span("Third", BoundingBox(10, 605, 100, 20))

    merged = merge_band_spans(
        PAGE, bands, [[far, left_out], [standing_for_it, cut]]
    )

    assert merged == [far, standing_for_it, cut]
