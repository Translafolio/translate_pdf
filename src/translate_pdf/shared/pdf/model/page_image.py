from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PageImage:
    """A picture that fills one page, turned clockwise after its own orientation."""

    path: Path
    quarter_turns: int = 0
