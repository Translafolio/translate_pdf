import pytest

from translate_pdf.ocr2pdf.utils.text_similarity import (
    compact_text,
    letter_count,
    repeated_share,
)


def test_compact_text_drops_spaces_and_unifies_width_variants() -> None:
    assert compact_text(" Ｈｅｌｌｏ \n wor ld ") == "Helloworld"


def test_repeated_share_is_the_part_of_the_first_text_found_in_the_second() -> None:
    assert repeated_share("hello", "say hello now") == 1.0
    assert repeated_share("hello", "hallo") == pytest.approx(0.8)
    assert repeated_share("abc", "xyz") == 0.0


def test_repeated_share_keeps_the_order_of_the_text() -> None:
    assert repeated_share("abcd", "dcba") == pytest.approx(0.25)


@pytest.mark.parametrize(("first", "second"), [("", "text"), ("text", " "), ("", "")])
def test_repeated_share_of_nothing_is_zero(first: str, second: str) -> None:
    assert repeated_share(first, second) == 0.0


def test_letter_count_ignores_punctuation_and_spaces_but_counts_digits() -> None:
    assert letter_count("Hi, 2 you!?") == 6
    assert letter_count("!! ...") == 0
    assert letter_count("") == 0
