from collections.abc import Mapping
from dataclasses import dataclass

from .glossary_term_kind import GlossaryTermKind


@dataclass(frozen=True)
class GlossaryEntry:
    """A glossary term with all its translations, as listed to users.

    Attributes:
        source_language: Tag of the language the term is written in, spelled as in
            ``Language``.
        source_term: The term as printed.
        kind: What the term names.
        translations: Translation by the tag of each target language.
    """

    source_language: str
    source_term: str
    kind: GlossaryTermKind
    translations: Mapping[str, str]
