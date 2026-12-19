from translate_pdf.ocr2pdf.model.metadata import TextSpan
from translate_pdf.ocr2pdf.model.text_fragment import TextFragment
from translate_pdf.ocr2pdf.utils.text_rows import build_rows
from translate_pdf.shared.document.model.formula_mark import FormulaMark
from translate_pdf.shared.document.utils.text_markup import write_formula_mark

SIZE = 10.0
BOLD = "Times-Bold"
ITALIC = "Times-Italic"


def _fragment(
    text: str,
    x: float,
    baseline: float = 100.0,
    *,
    size: float = SIZE,
    width: float | None = None,
    font: str = "Times-Roman",
    formula: bool = False,
) -> TextFragment:
    right = x + (len(text) * size / 2 if width is None else width)
    return TextFragment(
        text,
        font,
        size,
        (x, baseline - size * 0.72, right, baseline + size * 0.22),
        baseline,
        0,
        formula=formula,
    )


def _texts(rows: list[list[TextSpan]]) -> list[list[str]]:
    return [[cell["text"] for cell in row] for row in rows]


def test_build_rows_orders_rows_from_top_to_bottom() -> None:
    rows = build_rows(
        [_fragment("second", 10, 120), _fragment("first", 10, 100)], scripts=False
    )

    assert _texts(rows) == [["first"], ["second"]]


def test_build_rows_joins_runs_on_one_baseline_into_a_single_cell() -> None:
    rows = build_rows(
        [_fragment("Hello", 10), _fragment(" world", 35.5, baseline=100.5)],
        scripts=False,
    )

    assert _texts(rows) == [["Hello world"]]
    (cell,) = rows[0]
    assert cell["bbox"][0] == 10
    assert cell["size"] == SIZE
    assert cell["font"] == "Times-Roman"


def test_build_rows_splits_cells_at_wide_gaps() -> None:
    fragments = [_fragment("Name", 10), _fragment("Age", 100)]

    assert _texts(build_rows(fragments, scripts=False)) == [["Name", "Age"]]
    assert _texts(build_rows(fragments, scripts=False, cell_gap=20.0)) == [
        ["Name Age"]
    ]


def test_build_rows_keeps_leader_dots_with_their_entry() -> None:
    rows = build_rows(
        [_fragment("Chapter", 10), _fragment(".....", 100), _fragment("7", 200)],
        scripts=False,
    )

    assert _texts(rows) == [["Chapter .....", "7"]]


def test_build_rows_ignores_blank_runs_at_the_edges_of_a_row() -> None:
    rows = build_rows(
        [_fragment("  ", 0), _fragment("a", 10), _fragment("b", 17), _fragment(" ", 30)],
        scripts=False,
    )

    assert _texts(rows) == [["a b"]]


def test_build_rows_writes_a_space_for_a_blank_run_between_words() -> None:
    rows = build_rows(
        [_fragment("ab", 10), _fragment(" ", 20, width=0.5), _fragment("cd", 20.5)],
        scripts=False,
    )

    assert _texts(rows) == [["ab cd"]]


def test_build_rows_leaves_no_space_between_touching_runs() -> None:
    rows = build_rows([_fragment("ab", 10), _fragment("cd", 20)], scripts=False)

    assert _texts(rows) == [["abcd"]]


def test_build_rows_marks_superscripts_and_subscripts() -> None:
    rows = build_rows(
        [
            _fragment("xy", 10),
            _fragment("2", 20, 96, size=6),
            _fragment("yz", 23),
            _fragment("i", 33, 103, size=6),
        ],
        scripts=True,
    )

    assert _texts(rows) == [["xy<sup>2</sup>yz<sub>i</sub>"]]


def test_build_rows_writes_a_subscript_before_the_superscript_above_it() -> None:
    rows = build_rows(
        [
            _fragment("xyz", 10),
            _fragment("2", 25, 96, size=6),
            _fragment("i", 25, 103, size=6),
        ],
        scripts=True,
    )

    assert _texts(rows) == [["xyz<sub>i</sub><sup>2</sup>"]]


def test_build_rows_closes_a_script_that_a_gap_separates_from_the_next_run() -> None:
    rows = build_rows(
        [
            _fragment("xyz", 10),
            _fragment("2", 25, 96, size=6),
            _fragment("next", 40),
        ],
        scripts=True,
    )

    assert _texts(rows) == [["xyz<sup>2</sup> next"]]


def test_build_rows_does_not_tag_scripts_when_it_cannot_measure_them() -> None:
    rows = build_rows(
        [_fragment("xyz", 10), _fragment("2", 25, 96, size=6)], scripts=False
    )

    assert _texts(rows) == [["xyz2"]]


def test_build_rows_attaches_small_runs_to_the_nearest_row() -> None:
    rows = build_rows(
        [
            _fragment("first", 10, 100),
            _fragment("second", 10, 120),
            _fragment("a", 43, 118, size=6),
        ],
        scripts=False,
    )

    assert _texts(rows) == [["first"], ["second a"]]


def test_build_rows_reads_a_block_of_only_small_text() -> None:
    rows = build_rows([_fragment("tiny", 10, size=5)], scripts=False)

    assert _texts(rows) == [["tiny"]]


def test_build_rows_keeps_inline_formulas_as_printed() -> None:
    mark = FormulaMark((22.0, 92.8, 32.0, 102.2), 100.0, "a/b")
    rows = build_rows(
        [
            _fragment("Take", 10, width=10),
            _fragment("a/b", 22, width=10, formula=True),
            _fragment("now", 36, width=15),
        ],
        scripts=True,
    )

    assert _texts(rows) == [[f"Take {write_formula_mark(mark)} now"]]


def test_build_rows_marks_a_word_in_another_style_than_the_block() -> None:
    rows = build_rows(
        [
            _fragment("this is a long plain sentence with", 10, width=170),
            _fragment(" Theorem", 182, font=BOLD),
            _fragment(" and", 220),
            _fragment(" ideas", 245, font=ITALIC),
        ],
        scripts=True,
    )

    text = rows[0][0]["text"]
    assert "<b>Theorem</b>" in text
    assert "<i>ideas</i>" in text
    assert "<b>and</b>" not in text


def test_build_rows_marks_only_the_style_that_most_of_the_block_lacks() -> None:
    rows = build_rows(
        [
            _fragment("a long bold sentence", 10, font=BOLD),
            _fragment("a long italic sentence", 10, 120, font=ITALIC),
            _fragment("another italic run", 10, 140, font=ITALIC),
        ],
        scripts=True,
    )

    assert _texts(rows) == [
        ["<b>a long bold sentence</b>"],
        ["a long italic sentence"],
        ["another italic run"],
    ]


def test_build_rows_marks_variables_set_in_a_math_italic_font() -> None:
    rows = build_rows(
        [
            _fragment("let", 10),
            _fragment(" x", 30, font="CMMI10"),
            _fragment(" be", 40),
        ],
        scripts=True,
    )

    assert _texts(rows) == [["let <i>x</i> be"]]


def test_build_rows_does_not_mark_single_letters_in_another_style() -> None:
    rows = build_rows(
        [_fragment("some text", 10), _fragment(" Z", 60, font=BOLD)], scripts=True
    )

    assert _texts(rows) == [["some text Z"]]


def test_build_rows_marks_a_cell_style_inside_a_script() -> None:
    rows = build_rows(
        [
            _fragment("xyzxyz", 10),
            _fragment("max", 40, 96, size=6, font=BOLD, width=9),
        ],
        scripts=True,
    )

    assert _texts(rows) == [["xyzxyz<sup><b>max</b></sup>"]]


def test_build_rows_writes_no_space_for_a_blank_run_inside_a_script() -> None:
    rows = build_rows(
        [
            _fragment("xyz", 10),
            _fragment("2", 25, 96, size=6),
            _fragment(" ", 28, width=0.5),
            _fragment("next", 40),
        ],
        scripts=True,
    )

    assert _texts(rows) == [["xyz<sup>2</sup> next"]]
