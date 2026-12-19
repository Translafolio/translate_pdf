from dataclasses import dataclass


@dataclass(frozen=True)
class FormulaMark:
    """Where an inline formula is printed on its page, and the text found there."""

    bbox: tuple[float, float, float, float]
    baseline: float
    text: str
