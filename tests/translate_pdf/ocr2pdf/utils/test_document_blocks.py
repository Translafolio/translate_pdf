import pytest

from translate_pdf.ocr2pdf.model.layout_box import LayoutBox
from translate_pdf.ocr2pdf.model.metadata import TextMetadata
from translate_pdf.ocr2pdf.model.text_fragment import TextFragment
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.utils.document_blocks import build_document_blocks

SIZE = 10.0
FULL = 200.0
WHOLE_PAGE = (0.0, 0.0, 400.0, 600.0)


def _line(
    text: str,
    row: int,
    *,
    x: float = 10.0,
    width: float = FULL,
    font: str = "Times-Roman",
    block: int = 0,
    horizontal: bool = True,
    size: float = SIZE,
) -> TextFragment:
    baseline = 50.0 + row * 14.0
    return TextFragment(
        text,
        font,
        size,
        (x, baseline - size * 0.72, x + width, baseline + size * 0.22),
        baseline,
        block,
        horizontal=horizontal,
    )


def _box(kind: TextRegionKind | None = TextRegionKind.PARAGRAPH) -> list[LayoutBox]:
    return [LayoutBox(kind, WHOLE_PAGE)]


def _texts(blocks: list[TextMetadata]) -> list[str]:
    return [block.text for block in blocks]


def _read(
    fragments: list[TextFragment],
    kind: TextRegionKind | None = TextRegionKind.PARAGRAPH,
    *,
    scripts: bool = False,
) -> list[TextMetadata]:
    return build_document_blocks(_box(kind), fragments, scripts=scripts)


def test_the_lines_of_a_paragraph_join_into_one_block() -> None:
    blocks = _read([_line("A sentence that is split-", 0), _line("ting here.", 1)])

    assert _texts(blocks) == ["A sentence that is splitting here."]
    assert blocks[0].kind is TextRegionKind.PARAGRAPH
    assert blocks[0].bounding_box.x == 10
    assert blocks[0].bounding_box.width == FULL


def test_a_box_without_kind_is_read_as_a_paragraph() -> None:
    blocks = _read([_line("plain words", 0)], None)

    assert blocks[0].kind is TextRegionKind.PARAGRAPH


def test_a_box_without_text_makes_no_block() -> None:
    assert _read([_line("   ", 0)]) == []
    assert build_document_blocks(_box(), [], scripts=False) == []


def test_text_outside_every_box_makes_a_paragraph_per_source_block() -> None:
    fragments = [
        _line("Left words", 0, x=500, block=1),
        _line("Right words", 0, x=700, block=2),
        _line("more left", 1, x=500, block=1),
    ]

    blocks = build_document_blocks(_box(), fragments, scripts=False)

    assert _texts(blocks) == ["Left words more left", "Right words"]


def test_text_belongs_to_the_smallest_box_around_its_middle() -> None:
    boxes = [
        LayoutBox(TextRegionKind.PARAGRAPH, WHOLE_PAGE),
        LayoutBox(TextRegionKind.TITLE, (0.0, 30.0, 300.0, 60.0)),
    ]
    fragments = [_line("A heading", 0, width=60), _line("Body text here", 5)]

    blocks = build_document_blocks(boxes, fragments, scripts=False)

    assert [(block.text, block.kind) for block in blocks] == [
        ("Body text here", TextRegionKind.PARAGRAPH),
        ("A heading", TextRegionKind.TITLE),
    ]


def test_rotated_text_is_kept_with_the_figures() -> None:
    fragments = [
        _line("Normal words", 0),
        _line("Axis label", 3, horizontal=False),
        _line("  ", 4, horizontal=False),
    ]

    blocks = _read(fragments)

    assert [(block.text, block.kind) for block in blocks] == [
        ("Normal words", TextRegionKind.PARAGRAPH),
        ("Axis label", TextRegionKind.FIGURE),
    ]


def test_a_heading_keeps_all_its_lines_as_one_block() -> None:
    blocks = _read(
        [_line("A long title that", 0, width=80), _line("wraps twice.", 1, width=60)],
        TextRegionKind.TITLE,
    )

    assert _texts(blocks) == ["A long title that wraps twice."]
    assert blocks[0].kind is TextRegionKind.TITLE


def test_each_cell_of_a_table_is_its_own_block() -> None:
    fragments = [
        _line("Name", 0, width=30),
        _line("Age", 0, x=100, width=20),
        _line("Ann", 1, width=30),
        _line("31", 1, x=100, width=10),
    ]

    blocks = _read(fragments, TextRegionKind.TABLE)

    assert _texts(blocks) == ["Name", "Age", "Ann", "31"]
    assert {block.kind for block in blocks} == {TextRegionKind.TABLE}


def test_a_paragraph_of_wide_gaps_is_read_as_a_grid_of_cells() -> None:
    fragments = [
        _line("alpha", 0, width=30),
        _line("beta", 0, x=100, width=30),
        _line("gamma", 1, width=30),
        _line("delta", 1, x=100, width=30),
    ]

    blocks = _read(fragments)

    assert _texts(blocks) == ["alpha", "beta", "gamma", "delta"]


def test_a_single_wide_gap_among_many_rows_is_not_a_grid() -> None:
    fragments = [
        _line("alpha", 0, width=30),
        _line("beta", 0, x=100, width=30),
        *[_line(f"row {number} of text", number + 1) for number in range(4)],
    ]

    blocks = _read(fragments)

    assert len(blocks) == 1


def test_a_formula_block_keeps_its_lines_as_printed() -> None:
    blocks = _read(
        [_line("E = m", 0, width=30), _line("c squared", 1, width=40)],
        TextRegionKind.FORMULA,
    )

    assert _texts(blocks) == ["E = m\nc squared"]
    assert blocks[0].kind is TextRegionKind.FORMULA


def test_a_paragraph_in_a_fixed_width_font_is_code() -> None:
    fragments = [
        _line("for x in y:", 0, font="Courier", width=70),
        _line("    print(x)", 1, font="Courier", width=70),
    ]

    blocks = _read(fragments)

    assert _texts(blocks) == ["for x in y:\nprint(x)"]
    assert blocks[0].kind is TextRegionKind.CODE


def test_one_line_of_a_fixed_width_font_is_not_code() -> None:
    blocks = _read([_line("x = 1", 0, font="Courier", width=40)])

    assert blocks[0].kind is TextRegionKind.PARAGRAPH


def test_a_heading_in_a_fixed_width_font_is_not_code() -> None:
    fragments = [
        _line("two", 0, font="Courier", width=20),
        _line("lines", 1, font="Courier", width=20),
    ]

    blocks = _read(fragments, TextRegionKind.TITLE)

    assert blocks[0].kind is TextRegionKind.TITLE


def test_a_mixed_font_paragraph_is_not_code() -> None:
    fragments = [
        _line("call", 0, font="Courier", width=20),
        _line("some ordinary prose follows here", 1, width=150),
    ]

    blocks = _read(fragments)

    assert blocks[0].kind is TextRegionKind.PARAGRAPH


def test_a_new_sentence_with_an_indent_starts_a_paragraph() -> None:
    fragments = [
        _line("The first paragraph ends here.", 0),
        _line("The second one starts indented", 1, x=25, width=185),
    ]

    assert _texts(_read(fragments)) == [
        "The first paragraph ends here.",
        "The second one starts indented",
    ]


def test_an_indent_after_an_unfinished_sentence_continues_the_paragraph() -> None:
    fragments = [
        _line("The first paragraph goes on and", 0),
        _line("continues after the break", 1, x=25, width=185),
    ]

    assert _texts(_read(fragments)) == [
        "The first paragraph goes on and continues after the break"
    ]


def test_a_list_item_is_not_split_by_the_indent_of_its_wrapped_lines() -> None:
    fragments = [
        _line("1. The item ends here.", 0),
        _line("And goes on indented", 1, x=25, width=185),
    ]

    blocks = _read(fragments, TextRegionKind.LIST_ITEM)

    assert _texts(blocks) == ["1. The item ends here. And goes on indented"]


def test_a_sentence_end_before_a_short_line_starts_a_new_paragraph() -> None:
    fragments = [
        _line("A paragraph that stops early.", 0, width=100),
        _line("The next paragraph.", 1, width=FULL),
    ]

    assert _texts(_read(fragments)) == [
        "A paragraph that stops early.",
        "The next paragraph.",
    ]


def test_a_short_line_that_ends_no_sentence_keeps_the_paragraph() -> None:
    fragments = [
        _line("A line that stops early and", 0, width=100),
        _line("carries on to a long final line.", 1, width=FULL),
    ]

    assert len(_read(fragments)) == 1


def test_a_closing_quote_after_the_full_stop_still_ends_the_sentence() -> None:
    fragments = [
        _line('He said "stop."', 0, width=100),
        _line("Then he left the room.", 1, width=FULL),
    ]

    assert len(_read(fragments)) == 2


def test_a_cjk_full_stop_ends_a_sentence() -> None:
    fragments = [
        _line("これは文です。", 0, width=100),
        _line("次の文です", 1, width=FULL),
    ]

    assert len(_read(fragments)) == 2


def test_lines_that_all_stop_short_keep_their_breaks() -> None:
    fragments = [
        _line("Roses are red", 0, width=100),
        _line("Violets are blue", 1, width=110),
        _line("Sugar is sweet", 2, width=90),
        _line("And so are you", 3, width=FULL),
    ]

    assert _texts(_read(fragments)) == [
        "Roses are red",
        "Violets are blue",
        "Sugar is sweet",
        "And so are you",
    ]


def test_two_short_lines_are_never_taken_for_verse() -> None:
    fragments = [
        _line("Short line one", 0, width=40),
        _line("short line two", 1, width=FULL),
    ]

    assert len(_read(fragments)) == 1


def test_a_reference_entry_starts_its_own_paragraph_and_is_a_reference() -> None:
    fragments = [
        _line("[1] A. Author. A paper. 2019.", 0),
        _line("[2] B. Writer. Another paper. 2020.", 1),
    ]

    blocks = _read(fragments)

    assert _texts(blocks) == [
        "[1] A. Author. A paper. 2019.",
        "[2] B. Writer. Another paper. 2020.",
    ]
    assert {block.kind for block in blocks} == {TextRegionKind.REFERENCE}


def test_an_algorithm_step_starts_its_own_paragraph() -> None:
    fragments = [
        _line("Repeat until the loop", 0),
        _line("t \u2190 t + 1", 1, width=60),
        _line("x \u2190 f(x)", 2, width=60),
    ]

    assert _texts(_read(fragments)) == [
        "Repeat until the loop",
        "t \u2190 t + 1",
        "x \u2190 f(x)",
    ]


def test_a_bold_run_in_heading_with_a_number_starts_its_own_paragraph() -> None:
    fragments = [
        _line("A plain sentence of the proof that ends here.", 0),
        _line("Theorem 4.1.", 1, font="Times-Bold", width=60),
        _line("Every bounded set is compact", 1, x=75, width=135),
    ]

    blocks = _read(fragments, scripts=True)

    assert _texts(blocks) == [
        "A plain sentence of the proof that ends here.",
        "<b>Theorem 4.1.</b> Every bounded set is compact",
    ]


def test_a_bold_label_with_a_colon_starts_its_own_paragraph() -> None:
    fragments = [
        _line("The setup is finished.", 0),
        _line("Require:", 1, font="Times-Bold", width=40),
        _line("an input array of numbers", 1, x=55, width=155),
    ]

    blocks = _read(fragments, scripts=True)

    assert len(blocks) == 2
    assert blocks[1].text.startswith("<b>Require:</b>")


def test_a_merely_bold_word_does_not_start_a_paragraph() -> None:
    fragments = [
        _line("The setup is finished.", 0),
        _line("Important", 1, font="Times-Bold", width=60),
        _line("words follow it in the sentence", 1, x=75, width=135),
    ]

    blocks = _read(fragments, scripts=True)

    assert _texts(blocks) == [
        "The setup is finished. <b>Important</b> words follow it in the sentence"
    ]


def test_a_style_mark_continuing_over_a_line_break_is_joined() -> None:
    blocks = _read(
        [
            _line("Some plain text that is quite long and then", 0, width=FULL),
            _line("some italic words", 1, font="Times-Italic", width=FULL),
            _line("more italic words here", 2, font="Times-Italic", width=FULL),
        ],
        scripts=True,
    )

    assert _texts(blocks) == [
        (
            "Some plain text that is quite long and then "
            "<i>some italic words more italic words here</i>"
        )
    ]


def test_wide_characters_join_without_a_space() -> None:
    fragments = [_line("日本語の文章が", 0), _line("続きます", 1, width=80)]

    assert _texts(_read(fragments)) == ["日本語の文章が続きます"]


@pytest.mark.parametrize("scripts", [True, False])
def test_blocks_come_in_box_order_then_loose_text_then_rotated_text(
    scripts: bool,
) -> None:
    boxes = [
        LayoutBox(TextRegionKind.TITLE, (0.0, 0.0, 400.0, 60.0)),
        LayoutBox(TextRegionKind.PARAGRAPH, (0.0, 60.0, 400.0, 200.0)),
    ]
    fragments = [
        _line("Body", 5),
        _line("Title", 0),
        _line("Loose", 0, x=900),
        _line("Rotated", 0, horizontal=False),
    ]

    blocks = build_document_blocks(boxes, fragments, scripts=scripts)

    assert _texts(blocks) == ["Title", "Body", "Loose", "Rotated"]
