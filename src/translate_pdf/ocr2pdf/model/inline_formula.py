from dataclasses import dataclass


@dataclass(frozen=True)
class InlineFormula:
    """A fraction, root or similar within a sentence, which plain text cannot state.

    ``bbox`` holds all its ink and ``baseline`` is that of the sentence around it.
    """

    glyphs: frozenset[int]
    bbox: tuple[float, float, float, float]
    baseline: float
