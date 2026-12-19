from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentFit:
    """The room given to a block, and the largest setting of it that fits there."""

    room: tuple[float, float, float, float]
    scale: float
    line_height: float
