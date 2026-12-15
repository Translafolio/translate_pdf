"""Find page text that tries to give instructions to the model reading it."""

import hashlib
import re
import unicodedata
from collections.abc import Iterable

from ..model.constant import (
    INSTRUCTION_PATTERNS,
    INSTRUCTION_SPAN_PROMPT,
    PROMPT_GUARD_VERSION,
)

_PATTERN = re.compile(
    "|".join(f"(?:{pattern})" for pattern in INSTRUCTION_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)


def looks_like_instruction(text: str) -> bool:
    """Return whether ``text`` reads as an instruction to an AI model.

    Escaping cannot stop this text, because it is printed on the page and read
    as an image or as plain words. Callers contain it instead of trusting it.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    spaced = " ".join(folded.split())
    compact = "".join(folded.split())
    return _PATTERN.search(spaced) is not None or _PATTERN.search(compact) is not None


def instruction_span_ids(texts: Iterable[str]) -> frozenset[int]:
    """Return the positions of the texts that read as instructions."""
    return frozenset(
        index for index, text in enumerate(texts) if looks_like_instruction(text)
    )


def guarded_prompt_version(base_version: str, has_instruction_spans: bool) -> str:
    """Return ``base_version`` unchanged without such spans, else a version for them.

    Pages that never held one keep their existing cache entries. The result has
    the base version's length.
    """
    if not has_instruction_spans:
        return base_version
    identity = f"{base_version}\n{PROMPT_GUARD_VERSION}{INSTRUCTION_SPAN_PROMPT}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[: len(base_version)]
