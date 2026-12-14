"""Fuzzy matching of title guesses against known series."""

from collections.abc import Sequence
from difflib import SequenceMatcher

from ..model.constant import SERIES_AMBIGUOUS_SCORE_MARGIN, SERIES_MINIMUM_MATCH_SCORE
from ..model.series import Series
from .series_title import normalize_series_title


def find_series_by_name(name: str, catalog: Sequence[Series]) -> Series | None:
    """Return the series whose title or alias equals ``name`` once normalized."""
    normalized = normalize_series_title(name)
    for series in catalog:
        if any(normalize_series_title(known) == normalized for known in series.names):
            return series
    return None


def match_series(
    guesses: Sequence[str],
    catalog: Sequence[Series],
) -> tuple[Series, float] | None:
    """Return the best matching series and its score, or None.

    A match needs the minimum score, and no other series may score within the
    ambiguity margin of it: a wrong glossary is worse than none.
    """
    scores: dict[int, tuple[Series, float]] = {}
    for series in catalog:
        score = max(
            (
                _similarity(guess, normalize_series_title(known))
                for guess in guesses
                for known in series.names
            ),
            default=0.0,
        )
        if score >= SERIES_MINIMUM_MATCH_SCORE:
            scores[series.id] = (series, score)
    ranked = sorted(scores.values(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < SERIES_AMBIGUOUS_SCORE_MARGIN:
        return None
    return ranked[0]


def _similarity(guess: str, known: str) -> float:
    """Compare without spaces, so ``onepiece`` and ``one piece`` are equal."""
    compact_guess = guess.replace(" ", "")
    compact_known = known.replace(" ", "")
    if not compact_guess or not compact_known:
        return 0.0
    return SequenceMatcher(None, compact_guess, compact_known, autojunk=False).ratio()
