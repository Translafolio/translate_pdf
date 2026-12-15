"""Replace near-misses of glossary terms in OCR text, in any script.

A near-miss differs from a term only by look-alike glyphs, such as 工 for エ,
or, for longer terms, by one character. Korean compares by letters (jamo), so
one wrong letter inside a syllable counts as one difference. Arabic folds
vowel marks and letter variants such as أ and ا before comparing.
"""

import re
import unicodedata
from collections.abc import Sequence

from ..model.constant import (
    ARABIC_LETTER_VARIANTS,
    GLOSSARY_CONFUSABLE_GROUPS,
    GLOSSARY_CORRECTION_MAXIMUM_DISTANCE,
    GLOSSARY_CORRECTION_MINIMUM_JAMO_LENGTH,
    GLOSSARY_CORRECTION_MINIMUM_LENGTH,
)
from .term_matching import is_spaced_script, normalize_term_text

_CONFUSABLES = {
    character: group[0] for group in GLOSSARY_CONFUSABLE_GROUPS for character in group
}
_WORD_PATTERN = re.compile(r"\w+(?:['’-]\w+)*")


def correct_glossary_terms(text: str, terms: Sequence[str]) -> tuple[str, int]:
    """Return ``text`` with near-misses of ``terms`` replaced, and their count.

    Text that already matches a term, or matches another glossary term, is left
    unchanged. Longer terms are applied first.
    """
    keys = {_comparison_key(_compact(term)) for term in terms if term.strip()}
    corrected = text
    count = 0
    for term in sorted({term.strip() for term in terms if term.strip()}, key=len, reverse=True):
        if is_spaced_script(normalize_term_text(term)):
            corrected, fixed = _correct_words(corrected, term, keys)
        else:
            corrected, fixed = _correct_compact(corrected, term, keys)
        count += fixed
    return corrected, count


def _correct_compact(text: str, term: str, keys: set[str]) -> tuple[str, int]:
    """Correct a term written without spaces, across line or column breaks."""
    positions = [index for index, character in enumerate(text) if not character.isspace()]
    compact = "".join(text[index] for index in positions)
    target = unicodedata.normalize("NFKC", _compact(term))
    target_key = _comparison_key(target)
    # Correct occurrences must never be widened into their neighbors, so a
    # near-miss window may not overlap one: "なエルバフ" keeps its な.
    exact_starts = [
        index
        for index in range(len(compact) - len(target) + 1)
        if unicodedata.normalize("NFKC", compact[index : index + len(target)]) == target
    ]
    replacements: list[tuple[int, int]] = []
    start = 0
    while start < len(compact):
        length, exact = _window_match(compact, start, target, target_key, keys)
        if length and not exact and _overlaps_exact(
            start, start + length, exact_starts, len(target)
        ):
            length = 0
        if length and not exact:
            replacements.append((start, start + length))
        start += length or 1
    characters = list(text)
    for first, end in reversed(replacements):
        if end - first == len(target):
            # Same length: keep the original line breaks between characters.
            for offset, character in enumerate(target):
                characters[positions[first + offset]] = character
        else:
            characters[positions[first] : positions[end - 1] + 1] = list(target)
    return "".join(characters), len(replacements)


def _overlaps_exact(start: int, end: int, exact_starts: list[int], size: int) -> bool:
    return any(start < exact + size and exact < end for exact in exact_starts)


def _window_match(
    compact: str,
    start: int,
    target: str,
    target_key: str,
    keys: set[str],
) -> tuple[int, bool]:
    """Return the matched window length at ``start`` and whether it is exact.

    Among near-miss windows, one whose ends match the term wins, then the
    smallest difference, so "エルババフ" is read as one extra バ, not as a
    wrong last character followed by a stray フ.
    """
    candidates: list[tuple[bool, int, int]] = []
    for length in (len(target), len(target) - 1, len(target) + 1):
        if length < 1 or start + length > len(compact):
            continue
        window = unicodedata.normalize("NFKC", compact[start : start + length])
        if window == target:
            return length, True
        if length != len(target) and min(length, len(target)) < (
            GLOSSARY_CORRECTION_MINIMUM_LENGTH
        ):
            continue
        window_key = _comparison_key(window)
        if window_key != target_key and window_key in keys:
            return 0, False
        same_ends = _same_ends(window_key, target_key)
        if length != len(target) and not same_ends:
            # A missing or extra character must lie inside the term; at an end
            # it is a neighbor of the term, not part of it.
            continue
        if _is_near(window_key, target_key):
            distance = 0 if window_key == target_key else 1
            candidates.append((not same_ends, distance, length))
    if not candidates:
        return 0, False
    return min(candidates)[2], False


def _same_ends(window_key: str, target_key: str) -> bool:
    return (
        bool(window_key)
        and bool(target_key)
        and window_key[0] == target_key[0]
        and window_key[-1] == target_key[-1]
    )


def _correct_words(text: str, term: str, keys: set[str]) -> tuple[str, int]:
    """Correct a term in a script written with spaces, matching whole words."""
    word_count = len(term.split())
    target_key = _comparison_key(_compact(term))
    words = list(_WORD_PATTERN.finditer(text))
    replacements: list[tuple[int, int, str]] = []
    index = 0
    while index + word_count <= len(words):
        first, last = words[index], words[index + word_count - 1]
        window = text[first.start() : last.end()]
        window_key = _comparison_key(_compact(window))
        if window_key == target_key or (window_key in keys):
            index += word_count
            continue
        if _is_near(window_key, target_key):
            replacement = term.upper() if window.isupper() else term
            replacements.append((first.start(), last.end(), replacement))
            index += word_count
            continue
        index += 1
    for start, end, replacement in reversed(replacements):
        text = text[:start] + replacement + text[end:]
    return text, len(replacements)


def _is_near(candidate: str, target: str) -> bool:
    if candidate == target:
        return True
    if any("\uac00" <= character <= "\ud7a3" for character in target):
        candidate_letters = unicodedata.normalize("NFD", candidate)
        target_letters = unicodedata.normalize("NFD", target)
        return len(target_letters) >= GLOSSARY_CORRECTION_MINIMUM_JAMO_LENGTH and (
            _edit_distance(candidate_letters, target_letters)
            <= GLOSSARY_CORRECTION_MAXIMUM_DISTANCE
        )
    return len(target) >= GLOSSARY_CORRECTION_MINIMUM_LENGTH and (
        _edit_distance(candidate, target) <= GLOSSARY_CORRECTION_MAXIMUM_DISTANCE
    )


def _comparison_key(value: str) -> str:
    folded = normalize_term_text(value)
    return "".join(
        ARABIC_LETTER_VARIANTS.get(character, _CONFUSABLES.get(character, character))
        for character in folded
    )


def _compact(value: str) -> str:
    return "".join(value.split())


def _edit_distance(first: str, second: str) -> int:
    """Return the Levenshtein distance, stopping early past the allowed one."""
    if abs(len(first) - len(second)) > GLOSSARY_CORRECTION_MAXIMUM_DISTANCE:
        return GLOSSARY_CORRECTION_MAXIMUM_DISTANCE + 1
    previous = list(range(len(second) + 1))
    for row, first_character in enumerate(first, start=1):
        current = [row]
        for column, second_character in enumerate(second, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (first_character != second_character),
                )
            )
        if min(current) > GLOSSARY_CORRECTION_MAXIMUM_DISTANCE:
            return GLOSSARY_CORRECTION_MAXIMUM_DISTANCE + 1
        previous = current
    return previous[-1]
