import pytest

from translate_pdf.ocr2pdf.model.metadata import TextSpan
from translate_pdf.ocr2pdf.utils.vertical_text import (
    is_vertical_page,
    read_vertical_page,
)


def _line(
    text: str, x: float, y: float, width: float = 20, height: float = 80
) -> TextSpan:
    return {
        "text": text,
        "font": "",
        "size": min(width, height),
        "bbox": (x, y, x + width, y + height),
    }


def _texts(lines: list[TextSpan]) -> list[str]:
    return [line["text"] for line in lines]


@pytest.mark.parametrize(
    ("lines", "vertical"),
    [
        ([], False),
        ([_line("abcd", 0, 0)], True),
        ([_line("abcd", 0, 0, width=80, height=20)], False),
        # One tall character says nothing about the writing direction.
        ([_line("I", 0, 0)], False),
        ([_line("abc", 0, 0), _line("abcd", 50, 0, width=80, height=20)], False),
        ([_line("abcde", 0, 0), _line("abcd", 50, 0, width=80, height=20)], True),
    ],
)
def test_page_is_vertical_when_most_characters_are_in_columns(
    lines: list[TextSpan], vertical: bool
) -> None:
    assert is_vertical_page(lines) is vertical


def test_joins_touching_columns_from_right_to_left() -> None:
    lines = [
        _line("third", 100, 12, width=18),
        _line("first", 140, 10, width=22),
        _line("second", 120, 11),
    ]

    assert read_vertical_page(lines) == [
        {
            "text": "firstsecondthird",
            "font": "",
            "size": 20,
            "bbox": (100, 10, 162, 92),
        }
    ]


def test_column_between_two_groups_joins_them() -> None:
    lines = [_line("left", 100, 0), _line("right", 140, 0), _line("middle", 120, 0)]

    assert _texts(read_vertical_page(lines)) == ["rightmiddleleft"]


def test_a_single_character_continues_a_column() -> None:
    lines = [_line("ab", 120, 0), _line("c", 100, 0, height=20)]

    assert _texts(read_vertical_page(lines)) == ["abc"]


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(_line("far", 70, 0), id="wide-gap"),
        pytest.param(_line("low", 100, 60), id="little-vertical-overlap"),
        pytest.param(_line("ruby", 112, 0, width=8), id="much-narrower"),
        pytest.param(_line("flat", 60, 0, width=60, height=20), id="horizontal"),
    ],
)
def test_keeps_lines_apart_that_are_not_neighboring_columns(other: TextSpan) -> None:
    main = _line("main", 120, 0)

    assert _texts(read_vertical_page([main, other])) == ["main", other["text"]]


def test_orders_rows_from_top_and_each_row_from_right() -> None:
    lines = [
        _line("bottom left", 10, 200),
        _line("top left", 10, 30),
        _line("bottom right", 300, 210),
        _line("top right", 300, 0),
    ]

    assert _texts(read_vertical_page(lines)) == [
        "top right",
        "top left",
        "bottom right",
        "bottom left",
    ]
