from dataclasses import dataclass

from .series import Series
from .series_match_source import SeriesMatchSource


@dataclass(frozen=True)
class SeriesMatch:
    """The series chosen for a document, how it was found, and how well it matched.

    A metadata or file name match is a hint; its score is between the minimum
    match score and 1. Explicit and reused assignments score 1.
    """

    series: Series
    source: SeriesMatchSource
    score: float
