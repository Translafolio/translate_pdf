import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.ocr2pdf.model.text_fragment import TextFragment
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.text2pdf.utils.document_style import describe_block, span_box

PAGE = pymupdf.Rect(0, 0, 400, 600)
SIZE = 10.0


def _span(
    box: tuple[float, float, float, float],
    *,
    kind: TextRegionKind | None = TextRegionKind.PARAGRAPH,
    size: str = "10px",
    font: str | None = "Times-Roman",
) -> TextMetadata:
    x0, y0, x1, y1 = box
    return TextMetadata(
        "text", font, size, BoundingBox(x0, y0, x1 - x0, y1 - y0), kind
    )


def _row(
    baseline: float,
    left: float,
    right: float,
    *,
    size: float = SIZE,
    font: str = "Times-Roman",
    flags: int = 0,
    color: int = 0,
    text: str | None = None,
) -> TextFragment:
    return TextFragment(
        text or "x" * max(1, round((right - left) / 5)),
        font,
        size,
        (left, baseline - size * 0.72, right, baseline + size * 0.22),
        baseline,
        0,
        flags=flags,
        color=color,
    )


def _describe(
    spans: list[TextMetadata],
    fragments: list[TextFragment],
    index: int = 0,
):
    return describe_block(index, PageMetadata(1, spans), "translated", fragments, PAGE)


def test_span_box_turns_the_origin_and_size_into_corners() -> None:
    assert span_box(_span((10, 20, 50, 80))) == (10, 20, 50, 80)


def test_a_block_takes_its_style_from_the_text_it_replaces() -> None:
    box = (50, 100, 250, 136)
    rows = [
        _row(110, 50, 250, font="Helvetica-Bold", color=0xFF0000),
        _row(122, 50, 250, font="Helvetica-Bold", color=0xFF0000),
        _row(134, 50, 130, font="Helvetica-Bold", color=0xFF0000),
    ]

    block = _describe([_span(box, font="Helvetica")], rows)

    assert block.span_id == 0
    assert block.text == "translated"
    assert block.kind is TextRegionKind.PARAGRAPH
    assert block.bbox == box
    assert block.baseline == 110
    assert block.rows == 3
    assert block.size == SIZE
    assert block.line_height == pytest.approx(1.2)
    assert block.family == "sans-serif"
    assert block.bold and not block.italic
    assert block.color == "#ff0000"
    assert block.alignment == "justify"
    assert (block.indent, block.hanging) == (0.0, 0.0)


def test_runs_on_one_row_make_one_row() -> None:
    rows = [_row(110, 50, 150), _row(110.5, 150, 250), _row(122, 50, 250)]

    block = _describe([_span((50, 100, 250, 126))], rows)

    assert block.rows == 2


def test_scripts_do_not_make_rows_of_their_own() -> None:
    rows = [_row(110, 50, 250), _row(113, 100, 110, size=6), _row(122, 50, 250)]

    block = _describe([_span((50, 100, 250, 126))], rows)

    assert block.rows == 2
    assert block.line_height == pytest.approx(1.2)


@pytest.mark.parametrize(
    ("pitch", "expected"),
    [(10.2, 1.05), (12, 1.2), (30, 2.0)],
)
def test_the_row_pitch_is_kept_within_sensible_limits(
    pitch: float, expected: float
) -> None:
    rows = [_row(110, 50, 250), _row(110 + pitch, 50, 250)]

    block = _describe([_span((50, 100, 250, 150))], rows)

    assert block.line_height == pytest.approx(expected)


def test_a_block_without_source_text_is_described_from_its_box() -> None:
    block = _describe([_span((50, 100, 250, 124), size="10px")], [])

    assert block.rows == 2
    assert block.baseline == pytest.approx(100 + SIZE * 0.72)
    assert block.line_height == 1.15
    assert block.color == "#000000"
    assert not block.bold and not block.italic
    assert block.family == "serif"


def test_formulas_and_blank_runs_are_not_the_style_of_the_text() -> None:
    formula = TextFragment(
        "bold",
        "Times-Bold",
        SIZE,
        (60, 100, 90, 112),
        110,
        0,
        formula=True,
    )
    blank = _row(110, 100, 110, text="   ")

    block = _describe([_span((50, 100, 250, 112))], [formula, blank])

    assert not block.bold
    assert block.rows == 1
    assert block.color == "#000000"


@pytest.mark.parametrize(
    ("size", "expected"),
    [("12px", 12.0), ("12.5px", 12.5), ("11", 11.0), ("big", 11.0), ("0px", 11.0), ("-3px", 11.0)],
)
def test_the_font_size_of_a_span_is_read_or_defaulted(
    size: str, expected: float
) -> None:
    assert _describe([_span((0, 0, 100, 12), size=size)], []).size == expected


def test_a_heading_takes_the_largest_size_of_its_source() -> None:
    rows = [_row(112, 50, 150, size=14)]

    heading = _describe(
        [_span((50, 100, 150, 116), kind=TextRegionKind.HEADING, size="10px")], rows
    )
    body = _describe([_span((50, 100, 150, 116), size="10px")], rows)

    assert heading.size == 14
    assert body.size == 10


@pytest.mark.parametrize(
    ("font", "flags", "family"),
    [
        ("Courier", 0, "monospace"),
        ("Whatever", pymupdf.TEXT_FONT_MONOSPACED, "monospace"),
        ("Arial-BoldMT", 0, "sans-serif"),
        ("Garamond", 0, "serif"),
    ],
)
def test_the_family_is_told_by_the_fonts_name_and_flags(
    font: str, flags: int, family: str
) -> None:
    rows = [_row(110, 50, 250, flags=flags)]

    block = _describe([_span((50, 100, 250, 112), font=font)], rows)

    assert block.family == family


def test_a_span_without_a_font_name_is_set_in_serif() -> None:
    block = _describe([_span((50, 100, 250, 112), font=None)], [_row(110, 50, 250)])

    assert block.family == "serif"


def test_italic_and_bold_need_most_of_the_text() -> None:
    rows = [
        _row(110, 50, 250, font="Times-Italic", text="x" * 30),
        _row(122, 50, 250, font="Times-Roman", text="x" * 10),
    ]

    block = _describe([_span((50, 100, 250, 134))], rows)

    assert block.italic and not block.bold


def test_the_most_used_color_is_the_color_of_the_block() -> None:
    rows = [
        _row(110, 50, 250, color=0x0000FF, text="x" * 20),
        _row(122, 50, 250, color=0x00FF00, text="x" * 5),
    ]

    assert _describe([_span((50, 100, 250, 134))], rows).color == "#0000ff"


def test_rows_ending_together_are_justified() -> None:
    rows = [_row(110 + 12 * n, 50, 250) for n in range(4)]
    rows.append(_row(158, 50, 120))

    block = _describe([_span((50, 100, 250, 162))], rows)

    assert block.alignment == "justify"


def test_rows_ending_apart_are_left_aligned() -> None:
    rows = [_row(110, 50, 250), _row(122, 50, 180), _row(134, 50, 200), _row(146, 50, 90)]

    assert _describe([_span((50, 100, 250, 150))], rows).alignment == "left"


def test_two_rows_cannot_show_that_a_block_is_justified() -> None:
    rows = [_row(110, 50, 250), _row(122, 50, 100)]

    assert _describe([_span((50, 100, 250, 134))], rows).alignment == "left"


def test_rows_with_one_middle_are_centered() -> None:
    rows = [_row(110, 100, 200), _row(122, 80, 220), _row(134, 120, 180)]

    assert _describe([_span((80, 100, 220, 138))], rows).alignment == "center"


def test_rows_starting_together_with_one_middle_are_not_centered() -> None:
    rows = [_row(110, 100, 200), _row(122, 100, 200)]

    assert _describe([_span((100, 100, 200, 126))], rows).alignment == "left"


def test_a_lone_row_in_the_middle_of_the_page_is_centered() -> None:
    row = [_row(110, 150, 250)]

    block = _describe([_span((150, 100, 250, 114))], row)

    assert block.alignment == "center"


def test_a_lone_row_at_the_edge_of_the_page_is_not_centered() -> None:
    row = [_row(110, 10, 110)]

    assert _describe([_span((10, 100, 110, 114))], row).alignment == "left"


def test_a_lone_row_is_centered_in_the_column_around_it_not_the_page() -> None:
    column = _span((50, 50, 250, 400))
    inside = _span((100, 100, 200, 114))
    row = [_row(110, 100, 200)]

    centered = _describe([column, inside], row, index=1)
    # Beside the column's own middle, it is not centered in the column.
    off_middle = _describe(
        [column, _span((60, 100, 160, 114))], [_row(110, 60, 160)], index=1
    )

    assert centered.alignment == "center"
    assert off_middle.alignment == "left"


def test_the_first_row_of_a_paragraph_may_be_indented_or_hang() -> None:
    indented = [_row(110, 70, 250), _row(122, 50, 250), _row(134, 50, 250)]
    hanging = [_row(110, 50, 250), _row(122, 70, 250), _row(134, 70, 250)]
    even = [_row(110, 51, 250), _row(122, 50, 250), _row(134, 50, 250)]

    first = _describe([_span((50, 100, 250, 138))], indented)
    second = _describe([_span((50, 100, 250, 138))], hanging)
    third = _describe([_span((50, 100, 250, 138))], even)

    assert (first.indent, first.hanging) == (20.0, 0.0)
    assert (second.indent, second.hanging) == (0.0, 20.0)
    assert (third.indent, third.hanging) == (0.0, 0.0)
