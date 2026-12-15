import pytest

from translate_pdf.shared.glossary.model.constant import (
    GLOSSARY_CORRECTION_MAXIMUM_DISTANCE,
)
from translate_pdf.shared.glossary.utils.term_correction import (
    _edit_distance,
    _is_near,
    _same_ends,
    correct_glossary_terms,
)

TERMS = ["エルバフ", "ワノ国", "ルフィ", "冥界", "몽키 D. 루피", "Roronoa Zoro", "أحمد", " "]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("工ルバフに行く", ("エルバフに行く", 1)),
        ("エルパフ\nの冥界", ("エルバフ\nの冥界", 1)),
        ("エル\nパフ", ("エル\nバフ", 1)),
        ("エルババフ", ("エルバフ", 1)),
        ("「エルパフ」", ("「エルバフ」", 1)),
        ("몽키 D. 루퍼", ("몽키 D. 루피", 1)),
        ("ROROMOA ZORO!", ("RORONOA ZORO!", 1)),
        ("roronoa zorro", ("Roronoa Zoro", 1)),
        ("احمد", ("أحمد", 1)),
    ],
)
def test_near_misses_are_corrected(text: str, expected: tuple[str, int]) -> None:
    assert correct_glossary_terms(text, TERMS) == expected


@pytest.mark.parametrize(
    "text",
    [
        "「エルバフ」異界",
        "戦うなエルバフ!!!",
        "ずいぶんエルバフを",
        "エルバフフ",
        "エエルバフ",
        "エルフ",
        "エルバ\nフ",
        "Roronoa Zoro and Nami",
        "몽키 D. 루피",
        "",
    ],
)
def test_correct_text_and_neighbors_are_kept(text: str) -> None:
    assert correct_glossary_terms(text, TERMS) == (text, 0)


def test_other_glossary_terms_are_never_rewritten() -> None:
    terms = ["エルバフ", "エルバス", "Nami", "Nani"]

    assert correct_glossary_terms("エルバス", terms) == ("エルバス", 0)
    assert correct_glossary_terms("Nani", terms) == ("Nani", 0)


def test_short_terms_only_take_look_alike_glyphs() -> None:
    assert correct_glossary_terms("ワノ囯", ["ワノ国"]) == ("ワノ囯", 0)
    assert correct_glossary_terms("国", ["国"]) == ("国", 0)
    assert correct_glossary_terms("口", ["ロ"]) == ("ロ", 1)


def test_korean_compares_letters_and_skips_short_names() -> None:
    assert _is_near("루퍼", "루피") is False
    assert _is_near("몽키루퍼", "몽키루피") is True


def test_edit_distance_stops_past_the_allowed_distance() -> None:
    beyond = GLOSSARY_CORRECTION_MAXIMUM_DISTANCE + 1
    assert _edit_distance("abc", "abcdef") == beyond
    assert _edit_distance("abcd", "wxyz") == beyond
    assert _edit_distance("abcd", "abce") == 1


def test_same_ends_needs_both_keys() -> None:
    assert _same_ends("", "abc") is False
    assert _same_ends("abc", "aXc") is True
