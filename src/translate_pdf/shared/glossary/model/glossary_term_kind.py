from enum import StrEnum


class GlossaryTermKind(StrEnum):
    """What a glossary term names."""

    CHARACTER = "CHARACTER"
    PLACE = "PLACE"
    ORGANIZATION = "ORGANIZATION"
    TECHNIQUE = "TECHNIQUE"
    ITEM = "ITEM"
    OTHER = "OTHER"
