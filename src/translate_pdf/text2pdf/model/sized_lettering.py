from dataclasses import dataclass


@dataclass(frozen=True)
class SizedLettering:
    """The preferred size of a text, from its source, and the size that fits."""

    source_size: float
    fitted_size: float
