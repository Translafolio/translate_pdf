from dataclasses import dataclass


@dataclass(frozen=True)
class ReferencePage:
    source: str
    translations: tuple[str, ...]
    required_terms: tuple[str, ...] = ()
    # Furigana readings drawn beside these source words, as (word, reading).
    ruby: tuple[tuple[str, str], ...] = ()
