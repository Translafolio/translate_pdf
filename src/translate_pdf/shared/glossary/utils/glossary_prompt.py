"""Glossary text for translation prompts, and fingerprints for cache keys."""

import hashlib
import json
from collections.abc import Sequence

from ..model.constant import GLOSSARY_PROMPT
from ..model.glossary_term import GlossaryTerm


def build_glossary_prompt(terms: Sequence[GlossaryTerm]) -> str:
    """Return the prompt section for ``terms``, or an empty string for none."""
    if not terms:
        return ""
    entries = {term.source_term: term.translation for term in terms}
    return GLOSSARY_PROMPT + json.dumps(
        {"glossary": entries}, ensure_ascii=False, separators=(",", ":")
    )


def glossary_prompt_version(base_version: str, terms: Sequence[GlossaryTerm]) -> str:
    """Return ``base_version`` unchanged without terms, else a version covering them.

    Pages without glossary terms keep their existing translation cache entries.
    The result has the base version's length.
    """
    if not terms:
        return base_version
    identity = base_version + build_glossary_prompt(terms)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[: len(base_version)]


def hash_glossary(terms: Sequence[GlossaryTerm]) -> str:
    """Fingerprint a whole glossary, so editing it changes dependent cache keys."""
    payload = sorted(
        (term.source_term, term.translation, term.kind.value) for term in terms
    )
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def hash_source_terms(terms: Sequence[str]) -> str:
    """Fingerprint the source terms given to OCR as hints and corrections."""
    payload = sorted({term.strip() for term in terms if term.strip()})
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
