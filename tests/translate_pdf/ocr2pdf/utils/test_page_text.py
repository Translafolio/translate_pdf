import pytest

from translate_pdf.ocr2pdf.model.metadata import (
    BoundingBox,
    PageMetadata,
    TextMetadata,
)
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils import page_text
from translate_pdf.ocr2pdf.utils.page_text import build_plain_page_text


def _span(
    text: str,
    x: float = 0,
    y: float = 0,
    width: float = 100,
    height: float = 12,
    *,
    size: float = 10,
    kind: TextRegionKind | None = None,
) -> TextMetadata:
    return TextMetadata(text, None, f"{size:g}px", BoundingBox(x, y, width, height), kind)


def _text(*spans: TextMetadata) -> str:
    return build_plain_page_text(PageMetadata(1, list(spans)))


def test_a_page_without_text_is_empty() -> None:
    assert _text() == ""
    assert _text(_span(" \n"), _span("")) == ""


def test_printed_lines_join_into_blocks_by_where_they_stand() -> None:
    assert _text(
        _span("A title", size=20, height=24),
        _span("first line", y=26),
        _span("  ", y=39),
        _span("second line", y=39),
        _span("after a gap", y=70),
        _span("another column", x=300, y=83),
        _span("a whole\nparagraph", x=300, y=96, height=40),
    ) == (
        "A title\n\nfirst line\nsecond line\n\nafter a gap\n\nanother column\n\n"
        "a whole\nparagraph"
    )


def test_parts_of_one_printed_line_stay_on_it() -> None:
    assert _text(
        _span("Name:", width=30),
        _span("Ana", x=40, width=20),
        _span("Age: 12", x=200, width=40),
        _span("City: Lugo", y=13),
    ) == "Name: Ana\tAge: 12\nCity: Lugo"


def test_regions_of_a_vision_model_are_blocks_and_keep_their_text() -> None:
    assert _text(
        _span("Hey!\nWait <b>", kind=TextRegionKind.DIALOGUE),
        _span("What?", y=13, kind=TextRegionKind.DIALOGUE),
        _span("BOOM", y=26, kind=TextRegionKind.SOUND_EFFECT),
    ) == "Hey!\nWait <b>\n\nWhat?\n\nBOOM"


def test_document_blocks_lose_their_marks() -> None:
    formula = '<formula box="1.00,2.00,3.00,4.00" baseline="3.00">√x</formula>'
    assert _text(
        _span("The <i>big</i> title", kind=TextRegionKind.TITLE),
        _span(f"Let x<sup>2</sup> be {formula}, <b>so</b>", y=20, kind=TextRegionKind.PARAGRAPH),
        _span("print('<b>')\n  end", y=40, height=24, kind=TextRegionKind.CODE),
    ) == "The big title\n\nLet x2 be √x, so\n\nprint('<b>')\n  end"


def test_table_rows_are_lines_with_tabs_between_their_cells() -> None:
    table = TextRegionKind.TABLE
    assert _text(
        _span("Year", width=20, kind=table),
        _span("Total", x=30, width=20, kind=table),
        _span("2025", y=40, width=20, kind=table),
        _span("7", x=30, y=40, width=20, kind=table),
        _span("Table 1", y=60, kind=TextRegionKind.CAPTION),
    ) == "Year\tTotal\n2025\t7\n\nTable 1"


@pytest.mark.parametrize(
    ("kind", "separator"),
    [
        (TextRegionKind.LIST_ITEM, "\n"),
        (TextRegionKind.REFERENCE, "\n"),
        (TextRegionKind.PARAGRAPH, "\n\n"),
        (TextRegionKind.HEADING, "\n\n"),
    ],
)
def test_items_of_a_list_follow_each_other(kind: TextRegionKind, separator: str) -> None:
    items = (_span("one", height=30, kind=kind), _span("two", y=40, height=30, kind=kind))
    assert _text(*items) == f"one{separator}two"


def test_vertical_text_printed_by_character_reads_in_columns() -> None:
    def column(text: str, x: float, y: float) -> list[TextMetadata]:
        return [
            _span(character, x, y + index * 10, 10) for index, character in enumerate(text)
        ]

    right, left, far = column("吾輩は猫", 100, 0), column("である", 85, 0), column("名前は", 20, 0)
    # The engine may return them row by row, from left to right.
    rows = [item for row in zip(far, left, right, strict=False) for item in row]

    assert _text(*rows, right[-1]) == "吾輩は猫\nである\n\n名前は"


def test_short_horizontal_lines_are_not_columns() -> None:
    assert _text(
        _span("A", width=8),
        _span("b", y=13, width=8),
        _span("a long line of text", y=26, width=150),
    ) == "A\nb\na long line of text"


def test_pages_with_too_many_lines_are_not_searched_for_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    columns = [
        _span(letter, x, y * 10, 10, 10)
        for x, letters in ((20, "縦書"), (0, "の本"))
        for y, letter in enumerate(letters)
    ]
    assert _text(*columns) == "縦書\n\nの本"

    monkeypatch.setattr(page_text, "COPIED_UPRIGHT_CHARACTERS_LIMIT", 3)

    assert _text(*columns) == "縦\n書\n\nの\n本"
