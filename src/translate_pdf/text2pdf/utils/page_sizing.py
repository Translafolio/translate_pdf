"""Choose one text size for a page instead of one per box."""

from math import ceil
from statistics import median

from ..model.constant import (
    PAGE_SIZE_MAXIMUM_REDUCTION,
    PAGE_SIZE_PERCENTILE,
    PAGE_SIZE_TIER_RATIO,
)
from ..model.sized_lettering import SizedLettering


def page_text_sizes(lettering: list[SizedLettering]) -> list[float]:
    """Return the size each text should use so ordinary text matches on a page.

    Texts set near the page's usual source size share one size. It is taken low
    among the sizes that fit, so most boxes can reach it. Clearly larger source
    lettering, such as a shout, keeps its proportion to the rest, and smaller
    lettering, such as a footnote, keeps the size that fits it. No text shrinks
    far below the size that fits it.
    """
    if not lettering:
        return []
    usual = median(item.source_size for item in lettering)
    factors = [_tier(item.source_size / usual) for item in lettering]
    reached = sorted(
        item.fitted_size / factor for item, factor in zip(lettering, factors, strict=True)
    )
    shared = reached[ceil(len(reached) * PAGE_SIZE_PERCENTILE) - 1]
    return [
        item.fitted_size
        if factor < 1
        else max(shared * factor, item.fitted_size * PAGE_SIZE_MAXIMUM_REDUCTION)
        for item, factor in zip(lettering, factors, strict=True)
    ]


def _tier(ratio: float) -> float:
    """Return 1 for a size close to the usual one, else its own proportion."""
    return 1.0 if 1 / PAGE_SIZE_TIER_RATIO <= ratio <= PAGE_SIZE_TIER_RATIO else ratio
