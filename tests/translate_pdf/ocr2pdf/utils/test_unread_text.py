from translate_pdf.ocr2pdf.model.metadata import BoundingBox, TextMetadata, TextSpan
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils.unread_text import (
    find_unread_regions,
    insert_in_reading_order,
)

JAPANESE = "jpn"


def _span(text: str, x: float, y: float, width: float, height: float) -> TextMetadata:
    return TextMetadata(text, None, "30px", BoundingBox(x, y, width, height))


def _line(
    text: str, x0: float, y0: float, x1: float, y1: float, size: float = 40.0
) -> TextSpan:
    return {"text": text, "font": "", "size": size, "bbox": (x0, y0, x1, y1)}


def test_lines_outside_every_read_region_become_a_dialogue_region() -> None:
    read = _span("こんにちは", 0, 0, 50, 200)
    lines = [
        _line("こんにちは", 5, 5, 45, 195),
        _line("さようなら", 300, 0, 340, 200),
    ]

    (region,) = find_unread_regions([read], lines, JAPANESE)

    assert region.text == "さようなら"
    assert region.kind is TextRegionKind.DIALOGUE
    assert region.font_family is None
    assert region.bounding_box == BoundingBox(300, 0, 40, 200)
    assert region.font_size == "40px"


def test_adjacent_unread_lines_form_one_region_in_reading_order() -> None:
    lines = [
        _line("つづき", 300, 0, 340, 200),
        _line("はじめ", 350, 0, 390, 200),
    ]

    (region,) = find_unread_regions([], lines, JAPANESE)

    # Columns of vertical text read from right to left.
    assert region.text == "はじめ\nつづき"
    assert region.bounding_box == BoundingBox(300, 0, 90, 200)


def test_unread_rows_form_a_region_read_from_top_to_bottom() -> None:
    lines = [
        _line("ちいさな", 0, 60, 200, 100),
        _line("おおきな", 0, 0, 200, 40),
    ]

    (region,) = find_unread_regions([], lines, JAPANESE)

    assert region.text == "おおきな\nちいさな"


def test_far_apart_unread_lines_make_separate_regions() -> None:
    lines = [_line("ひとつめ", 0, 0, 200, 40), _line("ふたつめ", 0, 400, 200, 440)]

    regions = find_unread_regions([], lines, JAPANESE)

    assert [region.text for region in regions] == ["ひとつめ", "ふたつめ"]


def test_a_few_letters_are_not_taken_for_unread_text() -> None:
    assert find_unread_regions([], [_line("あい", 0, 0, 80, 40)], JAPANESE) == []


def test_text_much_smaller_than_the_read_lettering_is_left_out() -> None:
    read = _span("こんにちは", 0, 0, 50, 200)
    lines = [
        _line("こんにちは", 5, 5, 45, 195, size=40),
        _line("ちいさなもじ", 300, 0, 310, 200, size=10),
    ]

    assert find_unread_regions([read], lines, JAPANESE) == []


def test_text_in_another_script_than_the_languages_is_left_out() -> None:
    lines = [_line("ABCDEFG", 300, 0, 340, 200)]

    assert find_unread_regions([], lines, JAPANESE) == []


def test_a_region_covered_by_a_read_one_is_left_out() -> None:
    # A line that only half-overlaps a read box belongs to no region, yet most of
    # its own area lies under that box.
    read = _span("こんにちは", 0, 0, 100, 200)
    lines = [_line("さようなら", 60, 0, 160, 200)]

    assert find_unread_regions([read], lines, JAPANESE) == []


def test_a_region_barely_touching_a_read_one_is_kept() -> None:
    read = _span("こんにちは", 0, 0, 100, 200)
    lines = [_line("さようなら", 90, 0, 190, 200)]

    (region,) = find_unread_regions([read], lines, JAPANESE)

    assert region.text == "さようなら"


def test_a_region_is_placed_after_the_last_one_that_starts_above_it() -> None:
    top = _span("top", 0, 0, 10, 10)
    middle = _span("middle", 0, 100, 10, 10)
    bottom = _span("bottom", 0, 300, 10, 10)
    new = _span("new", 0, 150, 10, 10)

    assert insert_in_reading_order([top, middle, bottom], new) == [
        top,
        middle,
        new,
        bottom,
    ]


def test_a_region_above_everything_goes_first_and_below_everything_last() -> None:
    first = _span("first", 0, 100, 10, 10)
    above = _span("above", 0, 0, 10, 10)
    below = _span("below", 0, 500, 10, 10)

    assert insert_in_reading_order([first], above) == [above, first]
    assert insert_in_reading_order([first], below) == [first, below]
    assert insert_in_reading_order([], above) == [above]
