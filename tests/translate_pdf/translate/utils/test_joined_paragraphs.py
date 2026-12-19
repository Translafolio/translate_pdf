import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox, PageMetadata, TextMetadata
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.translate.utils.joined_paragraphs import (
    continues_text,
    find_joined_paragraphs,
    split_in_proportion,
)


def _span(
    box: tuple[float, float, float, float],
    kind: TextRegionKind | None = TextRegionKind.PARAGRAPH,
    text: str = "text",
) -> TextMetadata:
    return TextMetadata(text, None, "10px", BoundingBox(*box), kind)


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("The dog was", "running far", True),
        ("The end.", "next", False),
        ("What?", "and then", False),
        ('He said "wait"', "and left", True),
        ('He said "wait."', "and left", False),
        ("", "more", False),
        ("The dog was", "", False),
        ("The dog was", "Upper case", False),
        ("The dog was", "\u65e5\u672c", True),
        ("The <b>dog</b> was", "<i>running</i>", True),
        ("The dog was", "{v1} running", False),
    ],
)
def test_a_text_goes_on_when_the_next_starts_in_lower_case_without_a_sentence_end(
    before: str, after: str, expected: bool
) -> None:
    assert continues_text(before, after) is expected


def test_a_paragraph_split_across_columns_is_joined() -> None:
    page = PageMetadata(
        1,
        [
            _span((10, 10, 100, 200), text="The dog was"),
            _span((150, 10, 100, 200), text="running far away."),
        ],
    )

    assert find_joined_paragraphs(page) == {0: (0, 1)}


def test_a_paragraph_going_on_above_the_previous_block_is_joined() -> None:
    page = PageMetadata(
        1,
        [
            _span((10, 300, 100, 50), text="The dog was"),
            _span((10, 10, 100, 50), text="running far away."),
        ],
    )

    assert find_joined_paragraphs(page) == {0: (0, 1)}


def test_blocks_that_follow_each_other_in_a_column_stay_separate() -> None:
    page = PageMetadata(
        1,
        [
            _span((10, 10, 100, 50), text="The dog was"),
            _span((10, 70, 100, 50), text="running far away."),
        ],
    )

    assert find_joined_paragraphs(page) == {}


def test_a_figure_between_two_halves_does_not_part_them() -> None:
    page = PageMetadata(
        1,
        [
            _span((10, 10, 100, 200), text="The dog was"),
            _span((10, 220, 100, 50), TextRegionKind.FIGURE),
            _span((150, 10, 100, 200), text="running far away."),
        ],
    )

    assert find_joined_paragraphs(page) == {0: (0, 2)}


def test_a_heading_between_two_halves_does_part_them() -> None:
    page = PageMetadata(
        1,
        [
            _span((10, 10, 100, 200), text="The dog was"),
            _span((10, 220, 100, 20), TextRegionKind.HEADING),
            _span((150, 10, 100, 200), text="running far away."),
        ],
    )

    assert find_joined_paragraphs(page) == {}


def test_a_sentence_that_ended_is_not_joined_to_the_next_column() -> None:
    page = PageMetadata(
        1,
        [
            _span((10, 10, 100, 200), text="The dog ran."),
            _span((150, 10, 100, 200), text="running far away."),
        ],
    )

    assert find_joined_paragraphs(page) == {}


def test_three_columns_make_one_paragraph() -> None:
    page = PageMetadata(
        1,
        [
            _span((10, 10, 100, 200), text="The dog was"),
            _span((150, 10, 100, 200), text="running far and"),
            _span((300, 10, 100, 200), text="never stopped."),
        ],
    )

    assert find_joined_paragraphs(page) == {0: (0, 1, 2)}


def test_the_translation_is_split_where_its_source_was() -> None:
    assert split_in_proportion("one two three four five six", [1, 1], {}) == [
        "one two three",
        "four five six",
    ]
    assert split_in_proportion("one two three four five six", [1, 2, 1], {}) == [
        "one two",
        "three four",
        "five six",
    ]


def test_a_translation_without_a_place_to_break_cannot_be_split() -> None:
    assert split_in_proportion("oneword", [1, 1], {}) is None
    assert split_in_proportion("ab cd", [1, 1, 1], {}) is None


def test_wide_text_is_split_between_characters() -> None:
    assert split_in_proportion("\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8", [1, 1], {}) == [
        "\u65e5\u672c\u8a9e\u306e",
        "\u30c6\u30ad\u30b9\u30c8",
    ]


def test_a_row_never_starts_with_closing_punctuation() -> None:
    assert split_in_proportion("\u65e5\u672c\u3001\u8a9e", [1, 1], {}) == [
        "\u65e5",
        "\u672c\u3001\u8a9e",
    ]


def test_styled_text_is_not_split_inside_its_tags() -> None:
    parts = split_in_proportion("a <b>b c</b> d {v1} e", [1, 1], {"{v1}": "long protected text"})

    assert parts == ["a <b>b c</b> d", "{v1} e"]


def test_protected_text_counts_for_what_it_prints_not_for_its_mark() -> None:
    protected = {"{v1}": "x" * 40}

    assert split_in_proportion("{v1} aa bb cc", [1, 1], protected) == [
        "{v1}",
        "aa bb cc",
    ]
