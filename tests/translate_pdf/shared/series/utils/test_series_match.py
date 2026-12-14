from translate_pdf.shared.series.model.series import Series
from translate_pdf.shared.series.utils.series_match import (
    _similarity,
    find_series_by_name,
    match_series,
)

ONE_PIECE = Series(1, "One Piece", ("ワンピース",))
ONE_PUNCH = Series(2, "One Punch Man")
KAIJU = Series(3, "Kaiju No. 8")


def test_find_series_by_name_compares_normalized_titles_and_aliases() -> None:
    catalog = [ONE_PIECE, ONE_PUNCH]

    assert find_series_by_name("ONE_PIECE", catalog) == ONE_PIECE
    assert find_series_by_name("ワンピース", catalog) == ONE_PIECE
    assert find_series_by_name("Naruto", catalog) is None


def test_match_series_returns_the_best_close_match() -> None:
    assert match_series(["onepiece"], [ONE_PIECE, ONE_PUNCH]) == (ONE_PIECE, 1.0)
    found = match_series(["kaiju no 8"], [ONE_PIECE, KAIJU])
    assert found is not None
    assert found[0] == KAIJU


def test_match_series_rejects_weak_empty_and_ambiguous_matches() -> None:
    assert match_series(["naruto"], [ONE_PIECE, ONE_PUNCH]) is None
    assert match_series([], [ONE_PIECE]) is None
    twin = Series(9, "One Piece!")
    assert match_series(["one piece"], [ONE_PIECE, twin]) is None


def test_similarity_of_blank_names_is_zero() -> None:
    assert _similarity(" ", "one piece") == 0.0
    assert _similarity("one piece", "") == 0.0
