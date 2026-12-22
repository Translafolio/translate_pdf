from enum import StrEnum


class PdfCompression(StrEnum):
    """How much picture quality is given up; ``HIGH`` makes the smallest file."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
