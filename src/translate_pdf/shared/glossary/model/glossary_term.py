from dataclasses import dataclass

from .glossary_term_kind import GlossaryTermKind


@dataclass(frozen=True)
class GlossaryTerm:
    """A series term in the source language and its translation in one target."""

    source_term: str
    translation: str
    kind: GlossaryTermKind = GlossaryTermKind.OTHER
