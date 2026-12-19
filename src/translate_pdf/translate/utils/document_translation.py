"""Prepare the blocks of a document page for the model, and put its answer back."""

import hashlib
import logging
from dataclasses import replace

from ...ocr2pdf.model.constant import (
    DOCUMENT_REGION_KINDS,
    INTERPOSED_REGION_KINDS,
    UNTRANSLATED_REGION_KINDS,
)
from ...ocr2pdf.model.metadata import PageMetadata, TextMetadata
from ...ocr2pdf.model.text_region_kind import TextRegionKind
from ...ocr2pdf.utils.paragraphs import join_wrapped_text
from ...shared.document.utils.text_markup import plain_text
from ...shared.litellm.utils.payload import compact_json
from ...shared.prompt_guard.utils.instruction_detection import looks_like_instruction
from ..model.constant import (
    DOCUMENT_CONTEXT_CHARACTERS,
    DOCUMENT_CONTEXT_PROMPT,
    DOCUMENT_ECHO_MINIMUM_WORDS,
    DOCUMENT_TRANSLATION_PROMPT,
    DOCUMENT_TRANSLATION_RULES_VERSION,
)
from ..model.prepared_page import PreparedPage
from .joined_paragraphs import (
    continues_text,
    find_joined_paragraphs,
    split_in_proportion,
)
from .protected_text import has_words, protect_text, read_marks, restore_text

logger = logging.getLogger(__name__)


def prepare_page(
    page: PageMetadata,
    previous: PageMetadata | None = None,
    following: PageMetadata | None = None,
) -> PreparedPage:
    """Return what to send for a page; only document pages differ from their source."""
    if not any(span.kind in DOCUMENT_REGION_KINDS for span in page.text):
        return PreparedPage(page)
    protected: dict[str, str] = {}
    joined = find_joined_paragraphs(page)
    continued = {index for spans in joined.values() for index in spans[1:]}
    texts: list[str] = []
    for index, span in enumerate(page.text):
        if index in continued or span.kind in UNTRANSLATED_REGION_KINDS:
            texts.append("")
            continue
        text = span.text
        for other in joined.get(index, ())[1:]:
            text = join_wrapped_text(text, page.text[other].text)
        found: dict[str, str] = dict(protected)
        text = protect_text(text, found)
        if not has_words(text):
            texts.append("")
            continue
        protected = found
        texts.append(text)
    return PreparedPage(
        page=replace(
            page,
            text=[
                replace(span, text=text)
                for span, text in zip(page.text, texts, strict=True)
            ],
        ),
        prompt=DOCUMENT_TRANSLATION_PROMPT + _context_prompt(page, previous, following),
        protected=protected,
        joined=joined,
    )


def document_prompt_version(base_version: str, prepared: PreparedPage) -> str:
    """Return ``base_version`` unchanged for comics, else one covering the additions."""
    if not prepared.prompt:
        return base_version
    identity = f"{base_version}\n{DOCUMENT_TRANSLATION_RULES_VERSION}{prepared.prompt}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[: len(base_version)]


def find_changed_marks(
    sources: dict[int, str], translations: dict[int, str], protected: dict[str, str]
) -> set[int]:
    """Return the spans whose translation does not hold each of its marks once."""
    if not protected:
        return set()
    return {
        span_id
        for span_id, translation in translations.items()
        if sorted(read_marks(translation)) != sorted(read_marks(sources[span_id]))
    }


def may_stay_unchanged(span: TextMetadata) -> bool:
    """Return whether a block is short enough to be a name, kept as it is."""
    return (
        span.kind in DOCUMENT_REGION_KINDS
        and len(plain_text(span.text).split()) < DOCUMENT_ECHO_MINIMUM_WORDS
    )


def finish_translations(
    page: PageMetadata, prepared: PreparedPage, translations: dict[int, str]
) -> dict[int, str]:
    """Return the translation of every span of ``page``, in its own words and marks."""
    if not prepared.prompt:
        return translations
    finished: dict[int, str] = {}
    for span_id, translation in translations.items():
        if translation == prepared.page.text[span_id].text:
            continue
        spans = prepared.joined.get(span_id, (span_id,))
        weights = [len(plain_text(page.text[index].text)) for index in spans]
        parts = split_in_proportion(translation, weights, prepared.protected)
        if parts is None:
            logger.warning(
                "Translation kept the source page: %s span_ids: %s; "
                "it is too short to split between the columns of its paragraph",
                page.page,
                list(spans),
            )
            continue
        for index, part in zip(spans, parts, strict=True):
            finished[index] = restore_text(part, prepared.protected)
    return finished


def _context_prompt(
    page: PageMetadata, previous: PageMetadata | None, following: PageMetadata | None
) -> str:
    """Return the text around a page whose first or last sentence is cut."""
    context: dict[str, str] = {}
    first, last = _edge_paragraph(page, 1), _edge_paragraph(page, -1)
    before = _edge_paragraph(previous, -1)
    after = _edge_paragraph(following, 1)
    if first and before and continues_text(before, first):
        context["text_before"] = before[-DOCUMENT_CONTEXT_CHARACTERS:]
    if last and after and continues_text(last, after):
        context["text_after"] = after[:DOCUMENT_CONTEXT_CHARACTERS]
    if not context or any(looks_like_instruction(text) for text in context.values()):
        return ""
    return DOCUMENT_CONTEXT_PROMPT + compact_json(context)


def _edge_paragraph(page: PageMetadata | None, step: int) -> str:
    """Return the first or last running text of a page, unless another block is there."""
    for span in page.text[::step] if page else ():
        if span.kind is TextRegionKind.PARAGRAPH:
            return plain_text(span.text)
        if span.kind not in INTERPOSED_REGION_KINDS:
            return ""
    return ""
