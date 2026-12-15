"""Normalization of language tags stored next to translations."""

from ..model.constant import LANGUAGE_TAG_MAX_LENGTH


def normalize_source_language(language_tag: str) -> str:
    """Return the casefolded tag stored as a translation's source language.

    Raises:
        ValueError: If the tag is empty, too long, or not ASCII.
    """
    normalized = language_tag.strip().casefold()
    if (
        not normalized
        or len(normalized) > LANGUAGE_TAG_MAX_LENGTH
        or not normalized.isascii()
    ):
        raise ValueError("Source language must be an ASCII language tag")
    return normalized
