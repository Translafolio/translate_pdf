import pytest

from translate_pdf.translate.utils.protected_text import (
    has_words,
    protect_text,
    read_marks,
    restore_text,
)


def _protect(text: str) -> tuple[str, dict[str, str]]:
    protected: dict[str, str] = {}
    return protect_text(text, protected), protected


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("See https://example.com/a.b. for details", "https://example.com/a.b"),
        ("See www.example.com/page, then", "www.example.com/page"),
        ("Mail john.doe@example.org now", "john.doe@example.org"),
        ("DOI 10.1000/xyz123 here", "10.1000/xyz123"),
    ],
)
def test_links_addresses_and_dois_are_copied_without_the_punctuation_after_them(
    text: str, kept: str
) -> None:
    protected_text, protected = _protect(text)

    assert protected == {"{v1}": kept}
    assert protected_text == text.replace(kept, "{v1}")


def test_the_dots_before_a_page_number_are_copied() -> None:
    protected_text, protected = _protect("Chapter 1 ........ 7")

    assert protected_text == "Chapter 1{v1} 7"
    assert protected == {"{v1}": " ........"}


def test_marks_that_are_already_in_the_text_are_kept_as_they_were_written() -> None:
    protected_text, protected = _protect("keep {v1} and {V 2}")

    assert protected_text == "keep {v1} and {v2}"
    assert protected == {"{v1}": "{v1}", "{v2}": "{V 2}"}


def test_numbering_goes_on_from_the_marks_already_made() -> None:
    protected = {"{v1}": "kept"}

    assert protect_text("x \u2208 S", protected) == "x {v2}"
    assert protected == {"{v1}": "kept", "{v2}": "\u2208 S"}


@pytest.mark.parametrize(
    ("text", "expected", "kept"),
    [
        ("Take x \u2208 S and y \u2264 3 today", "Take x {v1} and y {v2} today", ["\u2208 S", "\u2264 3"]),
        ("where \u2211 over n", "where {v1} over n", ["\u2211"]),
        ("Let a<sub>i</sub> be small", "Let a{v1} be small", ["<sub>i</sub>"]),
        ("a <b>dG</b> b", "a {v1} b", ["<b>dG</b>"]),
        ("use <i>x</i> and 3 items", "use {v1} and 3 items", ["<i>x</i>"]),
        ("<b>x</b>", "{v1}", ["<b>x</b>"]),
    ],
)
def test_formulas_symbols_and_variables_are_kept_out_of_the_translation(
    text: str, expected: str, kept: list[str]
) -> None:
    protected_text, protected = _protect(text)

    assert protected_text == expected
    assert list(protected.values()) == kept


@pytest.mark.parametrize(
    "text",
    [
        "plain words here",
        "temperature 25 degrees",
        "the 1<sup>st</sup> time",
        "a <b>word</b> b",
        "so f(x) = x + 1, ok",
        "values (1, 2) and (3, 4)",
        "then 5 is fine",
    ],
)
def test_text_without_formulas_is_left_alone(text: str) -> None:
    protected_text, protected = _protect(text)

    assert protected_text == text
    assert protected == {}


@pytest.mark.parametrize(
    ("text", "expected", "kept"),
    [
        ("where x \u2208 S, and", "where x {v1}, and", "\u2208 S"),
        ("where 'x \u2208 S' and", "where 'x {v1}' and", "\u2208 S"),
        ("see (x \u2208 S holds", "see (x {v1} holds", "\u2208 S"),
        ("see x \u2208 S) holds", "see x {v1}) holds", "\u2208 S"),
        ("(x \u2208 S) holds", "(x {v1}) holds", "\u2208 S"),
    ],
)
def test_punctuation_and_brackets_around_a_formula_stay_in_the_text(
    text: str, expected: str, kept: str
) -> None:
    protected_text, protected = _protect(text)

    assert protected_text == expected
    assert protected == {"{v1}": kept}


def test_a_bracket_pair_inside_a_formula_stays_with_it() -> None:
    protected_text, protected = _protect("so x \u2208 [0, 1) now")

    assert protected_text == "so x {v1} now"
    assert protected == {"{v1}": "\u2208 [0, 1)"}


def test_words_between_formulas_keep_them_apart() -> None:
    protected_text, protected = _protect("x \u2208 S word y \u2208 T")

    assert protected_text == "x {v1} word y {v2}"
    assert list(protected.values()) == ["\u2208 S", "\u2208 T"]


def test_restoring_a_translation_puts_the_source_back_in_each_mark() -> None:
    protected = {"{v1}": "\u2208 S", "{v2}": "https://example.com"}

    assert restore_text("Sea x {v1} y {V 2}.", protected) == (
        "Sea x \u2208 S y https://example.com."
    )


def test_a_mark_the_translation_invented_is_left_as_it_is() -> None:
    assert restore_text("a {v9} b", {"{v1}": "x"}) == "a {v9} b"


def test_tags_without_their_pair_are_removed_from_a_translation() -> None:
    assert restore_text("a <b>open and {v1}", {"{v1}": "Z"}) == "a open and Z"
    assert restore_text("a <b>x</b> and <i>y", {}) == "a x and y"


def test_paired_tags_stay_in_a_translation() -> None:
    assert restore_text("a <b>x</b> <i>y</i>", {}) == "a <b>x</b> <i>y</i>"


def test_marks_are_read_in_order_in_their_normal_form() -> None:
    assert read_marks("x {v1} y { V 22 } {v3}") == ["{v1}", "{v22}", "{v3}"]
    assert read_marks("no marks") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("{v1} <b>{v2}</b> ", False),
        ("a word {v1}", True),
        ("x", False),
        ("{v1} 12 {v2}", False),
        ("<i>Hola</i> {v1}", True),
    ],
)
def test_a_text_has_words_when_something_besides_marks_and_symbols_is_left(
    text: str, expected: bool
) -> None:
    assert has_words(text) is expected
