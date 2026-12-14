from enum import StrEnum


class SeriesMatchSource(StrEnum):
    """Where a document's series came from, in decreasing order of trust."""

    EXPLICIT = "EXPLICIT"
    DOCUMENT = "DOCUMENT"
    METADATA = "METADATA"
    FILENAME = "FILENAME"
    PAGE = "PAGE"
