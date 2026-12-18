"""Translate a paragraph that is printed in several columns as one text."""

import re
from itertools import pairwise

from ...ocr2pdf.model.constant import INTERPOSED_REGION_KINDS
from ...ocr2pdf.model.metadata import PageMetadata, TextMetadata
from ...ocr2pdf.model.text_region_kind import TextRegionKind
from ...ocr2pdf.utils.paragraphs import has_wide_characters
from ...shared.document.utils.text_markup import STYLE_TAG, plain_text
from ..model.constant import PROTECTED_MARK_PATTERN

_SENTENCE_ENDS = ".!?:;\u2026\u3002\uff01\uff1f\uff1a\uff1b\u061f\u06d4\u0964"
_CLOSERS = "\"'\u201d\u2019\u00bb)]}\u300d\u300f\uff09"
_NO_ROW_START = "\u3001\u3002\uff0c\uff0e\uff01\uff1f\uff1a\uff1b\u300d\u300f\uff09\u3011\u300b\u30fc"
_PIECE = re.compile(rf"{PROTECTED_MARK_PATTERN}|{STYLE_TAG.pattern}|\s+|.", re.DOTALL)


def continues_text(before: str, after: str) -> bool:
    """Return whether ``after`` goes on with the sentence that ``before`` starts."""
    head = plain_text(before).rstrip().rstrip(_CLOSERS).rstrip()
    tail = plain_text(after).lstrip()
    if not head or not tail or head[-1] in _SENTENCE_ENDS:
        return False
    return tail[0].islower() or has_wide_characters(tail[0])


def find_joined_paragraphs(page: PageMetadata) -> dict[int, tuple[int, ...]]:
    """Map the first span of each split paragraph to all of its spans."""
    paragraphs: list[list[int]] = []
    for index, span in enumerate(page.text):
        if span.kind in INTERPOSED_REGION_KINDS:
            continue
        if span.kind is not TextRegionKind.PARAGRAPH:
            paragraphs.append([])
            continue
        previous = paragraphs[-1][-1] if paragraphs and paragraphs[-1] else None
        if (
            previous is not None
            and _is_apart(page.text[previous], span, index - previous)
            and continues_text(page.text[previous].text, span.text)
        ):
            paragraphs[-1].append(index)
        else:
            paragraphs.append([index])
    return {spans[0]: tuple(spans) for spans in paragraphs if len(spans) > 1}


def _is_apart(first: TextMetadata, second: TextMetadata, distance: int) -> bool:
    """Return whether something separates two blocks, or a column break does.

    Blocks that follow each other in a column were read as separate paragraphs.
    """
    upper, lower = first.bounding_box, second.bounding_box
    return (
        distance > 1
        or lower.x >= upper.x + upper.width
        or lower.y + lower.height <= upper.y
    )


def split_in_proportion(
    text: str, weights: list[int], protected: dict[str, str]
) -> list[str] | None:
    """Split a translation where its source was split, between two words.

    Returns None when a part would be left without text.
    """
    breaks, total = _possible_breaks(text, protected)
    parts: list[str] = []
    start = 0
    reached = 0
    for weight in weights[:-1]:
        reached += weight
        target = total * reached / sum(weights)
        later = [item for item in breaks if item[0] > start]
        if not later:
            return None
        position = min(later, key=lambda item: abs(item[1] - target))[0]
        parts.append(text[start:position].strip())
        start = position
    parts.append(text[start:].strip())
    return parts if all(parts) else None


def _possible_breaks(
    text: str, protected: dict[str, str]
) -> tuple[list[tuple[int, int]], int]:
    """Return places to split a text, with the printed length before each one."""
    pieces = list(_PIECE.finditer(text))
    breaks: list[tuple[int, int]] = []
    length = 0
    depth = 0
    for match, following in pairwise([*pieces, None]):
        if match is None:
            break
        piece = match.group()
        if STYLE_TAG.fullmatch(piece):
            depth += -1 if piece.startswith("</") else 1
            continue
        number = match[1]
        length += (
            len(plain_text(protected.get(f"{{v{number}}}", piece))) if number else len(piece)
        )
        if depth == 0 and following is not None and (
            piece.isspace()
            or (
                has_wide_characters(piece[-1])
                and has_wide_characters(following.group()[0])
                and following.group()[0] not in _NO_ROW_START
            )
        ):
            breaks.append((match.end(), length))
    return breaks, length
