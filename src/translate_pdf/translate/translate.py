import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import NoReturn

import psycopg2
from litellm.exceptions import APIError

from ..ocr2pdf.model.constant import OCR2PDF_FEATURE_NAME
from ..ocr2pdf.model.metadata import Ocr2PdfMetadata, PageMetadata
from ..ocr2pdf.utils.metadata import deserialize_ocr_metadata
from ..shared.database.model.translation_key import TranslationKey
from ..shared.database.model.translation_page_source import TranslationPageSource
from ..shared.database.utils.run_repository import (
    get_processing_run_path,
    get_processing_run_step_result,
)
from ..shared.database.utils.translation_repository import (
    begin_translation,
    fail_translation,
    get_completed_translation,
    get_target_language_id,
    get_translation_page_sources,
    hash_translation_source,
    save_translation,
)
from ..shared.glossary.model.glossary_term import GlossaryTerm
from ..shared.glossary.utils.glossary_prompt import (
    build_glossary_prompt,
    glossary_prompt_version,
)
from ..shared.glossary.utils.term_matching import select_page_terms
from ..shared.language.utils.language_tag import normalize_source_language
from ..shared.litellm.utils.payload import compact_json
from ..shared.litellm.utils.token_usage import TokenUsageCollector, track_token_usage
from ..shared.progress.model.run_event import RunStep
from ..shared.progress.utils.run_progress import StepProgress
from ..shared.prompt_guard.model.constant import INSTRUCTION_SPAN_PROMPT
from ..shared.prompt_guard.utils.instruction_detection import (
    guarded_prompt_version,
    instruction_span_ids,
)
from .model.constant import (
    CONTEXT_SAFETY_TOKENS,
    DEFAULT_TRANSLATION_MODEL,
    DOCUMENT_MARK_RETRY_PROMPT,
    TRANSLATION_PROMPT,
    TRANSLATION_PROMPT_VERSION,
)
from .model.metadata import (
    TranslatedPageMetadata,
    TranslationMetadata,
)
from .model.prepared_page import PreparedPage
from .model.text_batch import TranslationBatch
from .model.translation_provider_config import TranslationProviderConfig
from .model.translation_provider_type import TranslationProviderType
from .model.translation_request_context import TranslationRequestContext
from .model.translation_request_error import TranslationRequestError
from .model.translation_response_error import TranslationResponseError
from .providers.translation_provider import TranslationProvider
from .providers.translation_provider_factory import TranslationProviderFactory
from .utils.batching import (
    batch_page_spans,
    estimate_translation_batch,
    split_translation_batch,
)
from .utils.document_translation import (
    document_prompt_version,
    find_changed_marks,
    finish_translations,
    may_stay_unchanged,
    prepare_page,
)
from .utils.echo import find_unchanged_text_ids
from .utils.error_details import format_translation_request_error
from .utils.metadata import get_translation_path, write_translation_metadata
from .utils.protected_text import read_marks
from .utils.retry import is_context_window_error, is_output_repetition_error
from .utils.step_report import write_translation_step_report
from .utils.translation_cache import _build_translated_page, _restore_cached_page

logger = logging.getLogger(__name__)
type PendingTranslationBatch = tuple[TranslationBatch, int, tuple[str, ...]]


def _format_split_path(split_path: tuple[str, ...]) -> str:
    return "root" if not split_path else "root > " + " > ".join(split_path)


def _translate_page(
    page: PageMetadata,
    source_language: str,
    target_language: str,
    provider: TranslationProvider,
    glossary_terms: Sequence[GlossaryTerm] = (),
    prepared: PreparedPage | None = None,
) -> TranslatedPageMetadata:
    if source_language == target_language:
        return _build_translated_page(page, {}, {})
    source_page = page
    prepared = prepared or prepare_page(page)
    page = prepared.page
    prompt = (
        TRANSLATION_PROMPT.format(
            source_language=source_language, target_language=target_language
        )
        + prepared.prompt
        + build_glossary_prompt(glossary_terms)
    )
    isolated_ids = instruction_span_ids(span.text for span in page.text)
    batches = batch_page_spans(
        _without_spans(page, isolated_ids),
        prompt,
        provider.model,
        provider.context_window_tokens,
        provider.max_output_tokens,
    )
    if isolated_ids:
        # Text that addresses the model is translated alone, so it cannot sway
        # the translation of its neighbors, nor see them.
        logger.warning(
            "Translation isolated instruction-like spans page: %s spans: %s",
            page.page,
            len(isolated_ids),
        )
        batches.extend(
            estimate_translation_batch(
                {span_id: page.text[span_id].text},
                page.page,
                prompt + INSTRUCTION_SPAN_PROMPT,
                provider.model,
            )
            for span_id in sorted(isolated_ids)
        )
    translations: dict[int, str] = {}
    warnings: dict[int, str] = {}
    pending_batches: list[PendingTranslationBatch] = [
        (batch, batch_number, ())
        for batch_number, batch in reversed(list(enumerate(batches, start=1)))
    ]
    request_number = 0
    while pending_batches:
        batch, batch_number, split_path = pending_batches.pop()
        request_prompt = batch.prompt or prompt
        current_request = (batch, batch_number, split_path)
        request_number += 1
        batch_started_at = perf_counter()
        logger.info(
            "Translation request started page: %s batch: %s/%s request: %s "
            "split_path: %s spans: %s span_ids: %s estimated_input_tokens: %s "
            "estimated_output_tokens: %s",
            page.page,
            batch_number,
            len(batches),
            request_number,
            _format_split_path(split_path),
            len(batch.spans),
            list(batch.spans),
            batch.input_tokens,
            batch.output_tokens,
        )
        batch_translations = _request_translation_batch(
            page,
            current_request,
            request_prompt,
            provider,
            pending_batches,
            request_number,
            len(batches),
            batch_started_at,
        )
        if batch_translations is None:
            continue
        _handle_changed_marks(
            page,
            current_request,
            batch_translations,
            prepared.protected,
            request_prompt=request_prompt,
            provider=provider,
            pending_batches=pending_batches,
            translations=translations,
            warnings=warnings,
        )
        if _handle_unchanged_translations(
            page,
            current_request,
            batch_translations,
            source_language,
            target_language,
            total_batches=len(batches),
            request_number=request_number,
            request_prompt=request_prompt,
            provider=provider,
            pending_batches=pending_batches,
            translations=translations,
            warnings=warnings,
            started_at=batch_started_at,
        ):
            continue

        translations.update(batch_translations)
        logger.info(
            "Translation request completed page: %s batch: %s/%s request: %s "
            "split_path: %s translated_spans: %s elapsed_seconds: %.3f",
            page.page,
            batch_number,
            len(batches),
            request_number,
            _format_split_path(split_path),
            len(batch_translations),
            perf_counter() - batch_started_at,
        )

    return _build_translated_page(
        source_page, finish_translations(source_page, prepared, translations), warnings
    )


def _without_spans(page: PageMetadata, span_ids: frozenset[int]) -> PageMetadata:
    """Blank the given spans, keeping every other span's ID, so they are not batched."""
    if not span_ids:
        return page
    return replace(
        page,
        text=[
            replace(span, text="") if index in span_ids else span
            for index, span in enumerate(page.text)
        ],
    )


def _request_translation_batch(
    page: PageMetadata,
    current_request: PendingTranslationBatch,
    request_prompt: str,
    provider: TranslationProvider,
    pending_batches: list[PendingTranslationBatch],
    request_number: int,
    total_batches: int,
    started_at: float,
) -> dict[int, str] | None:
    batch, batch_number, split_path = current_request
    try:
        try:
            return provider.translate_batch(page.page, batch.spans, request_prompt)
        except TranslationResponseError as error:
            partial = _recover_incomplete_response(
                page,
                batch,
                error,
                batch_number,
                split_path,
                request_prompt,
                provider,
                pending_batches,
                request_number,
                total_batches,
            )
            if partial is None:
                raise
            return partial
    except (
        APIError,
        OSError,
        RuntimeError,
        TranslationResponseError,
        TypeError,
        ValueError,
    ) as error:
        reason = _translation_retry_reason(error)
        if reason is None:
            _raise_translation_request_error(
                error,
                page,
                batch,
                batch_number,
                split_path,
                request_number,
                total_batches,
                perf_counter() - started_at,
                provider,
                "provider request failed",
            )
        try:
            _queue_smaller_batches(
                pending_batches,
                (batch, batch_number, split_path),
                request_number,
                total_batches,
                page,
                request_prompt,
                provider,
                reason,
                perf_counter() - started_at,
                error,
            )
        except ValueError as split_error:
            _raise_translation_request_error(
                error,
                page,
                batch,
                batch_number,
                split_path,
                request_number,
                total_batches,
                perf_counter() - started_at,
                provider,
                f"{reason}; {split_error}",
            )
        return None


def _recover_incomplete_response(
    page: PageMetadata,
    batch: TranslationBatch,
    error: TranslationResponseError,
    batch_number: int,
    split_path: tuple[str, ...],
    request_prompt: str,
    provider: TranslationProvider,
    pending_batches: list[PendingTranslationBatch],
    request_number: int,
    total_batches: int,
) -> dict[int, str] | None:
    translations = error.translations
    if not error.retryable or not translations or translations.keys() >= batch.spans.keys():
        return None

    missing_spans = {
        span_id: text for span_id, text in batch.spans.items() if span_id not in translations
    }
    retry_prompt = (
        request_prompt
        + "\nUse this source context for meaning and terminology. "
        "Translate only IDs in the user's spans.\n"
        + compact_json(
            {
                "source_context": {
                    span_id: batch.spans[span_id] for span_id in translations
                }
            }
        )
    )
    pending_batches.append(
        (
            estimate_translation_batch(missing_spans, page.page, retry_prompt, provider.model),
            batch_number,
            split_path + ("incomplete",),
        )
    )
    logger.warning(
        "Translation response partially recovered page: %s batch: %s/%s "
        "request: %s retained_spans: %s retry_span_ids: %s",
        page.page,
        batch_number,
        total_batches,
        request_number,
        len(translations),
        list(missing_spans),
    )
    return translations


def _translation_retry_reason(error: Exception) -> str | None:
    if is_context_window_error(error):
        return "provider context limit"
    if is_output_repetition_error(error):
        return "provider output repetition limit"
    if isinstance(error, TranslationResponseError) and error.retryable:
        return error.reason
    return None


def _raise_translation_request_error(
    error: Exception,
    page: PageMetadata,
    batch: TranslationBatch,
    batch_number: int,
    split_path: tuple[str, ...],
    request_number: int,
    total_batches: int,
    elapsed_seconds: float,
    provider: TranslationProvider,
    reason: str,
) -> NoReturn:
    request_error = format_translation_request_error(
        error,
        TranslationRequestContext(
            page_number=page.page,
            batch_number=batch_number,
            total_batches=total_batches,
            request_number=request_number,
            split_path=_format_split_path(split_path),
            span_count=len(batch.spans),
            estimated_input_tokens=batch.input_tokens,
            estimated_output_tokens=batch.output_tokens,
            elapsed_seconds=elapsed_seconds,
            provider_name=provider.name,
            model=provider.model,
            reason=reason,
        ),
    )
    logger.error("%s", request_error)
    raise request_error from error


def _handle_changed_marks(
    page: PageMetadata,
    current_request: PendingTranslationBatch,
    batch_translations: dict[int, str],
    protected: dict[str, str],
    *,
    request_prompt: str,
    provider: TranslationProvider,
    pending_batches: list[PendingTranslationBatch],
    translations: dict[int, str],
    warnings: dict[int, str],
) -> None:
    """Take out translations that lost a formula or link, to ask for them once more."""
    batch, batch_number, split_path = current_request
    for span_id in sorted(
        find_changed_marks(batch.spans, batch_translations, protected)
    ):
        del batch_translations[span_id]
        retried = "marks" in split_path
        logger.warning(
            "Translation changed protected text page: %s span_id: %s action: %s",
            page.page,
            span_id,
            "keep the source" if retried else "retry alone",
        )
        source = batch.spans[span_id]
        if retried:
            translations[span_id] = source
            warnings[span_id] = (
                "Translation lost a formula or link, so the source text was kept."
            )
            continue
        retry_prompt = request_prompt + DOCUMENT_MARK_RETRY_PROMPT.format(
            marks=" ".join(read_marks(source)) or "none"
        )
        pending_batches.append(
            (
                estimate_translation_batch(
                    {span_id: source}, page.page, retry_prompt, provider.model
                ),
                batch_number,
                (*split_path, "marks"),
            )
        )


def _handle_unchanged_translations(
    page: PageMetadata,
    current_request: PendingTranslationBatch,
    batch_translations: dict[int, str],
    source_language: str,
    target_language: str,
    *,
    total_batches: int,
    request_number: int,
    request_prompt: str,
    provider: TranslationProvider,
    pending_batches: list[PendingTranslationBatch],
    translations: dict[int, str],
    warnings: dict[int, str],
    started_at: float,
) -> bool:
    batch, batch_number, split_path = current_request
    unchanged_ids = find_unchanged_text_ids(
        {span_id: batch.spans[span_id] for span_id in batch_translations},
        batch_translations,
        source_language,
        target_language,
    )
    unchanged_ids = {
        span_id
        for span_id in unchanged_ids
        if not may_stay_unchanged(page.text[span_id])
    }
    if not unchanged_ids:
        return False

    translations.update(
        {
            span_id: translated_text
            for span_id, translated_text in batch_translations.items()
            if span_id not in unchanged_ids
        }
    )
    unchanged_spans = {
        span_id: batch.spans[span_id] for span_id in sorted(unchanged_ids)
    }
    if len(batch.spans) == 1:
        span_id = next(iter(batch.spans))
        translations[span_id] = batch_translations[span_id]
        warnings[span_id] = "Translation matches the source text; verify manually."
        logger.warning(
            "Translation source echo retained page: %s batch: %s/%s "
            "request: %s split_path: %s span_id: %s warning: %s "
            "elapsed_seconds: %.3f",
            page.page,
            batch_number,
            total_batches,
            request_number,
            _format_split_path(split_path),
            span_id,
            warnings[span_id],
            perf_counter() - started_at,
        )
        return True

    unchanged_batch = estimate_translation_batch(
        unchanged_spans, page.page, request_prompt, provider.model
    )
    echo_path = split_path + ("echo",)
    logger.warning(
        "Translation source echo detected page: %s batch: %s/%s "
        "request: %s split_path: %s span_ids: %s action: isolate and retry",
        page.page,
        batch_number,
        total_batches,
        request_number,
        _format_split_path(split_path),
        sorted(unchanged_ids),
    )
    if len(unchanged_batch.spans) == 1:
        pending_batches.append((unchanged_batch, batch_number, echo_path))
        logger.info(
            "Translation source echo queued as a standalone request "
            "page: %s batch: %s/%s split_path: %s span_ids: %s",
            page.page,
            batch_number,
            total_batches,
            _format_split_path(echo_path),
            list(unchanged_batch.spans),
        )
    else:
        _queue_smaller_batches(
            pending_batches,
            (unchanged_batch, batch_number, echo_path),
            request_number,
            total_batches,
            page,
            request_prompt,
            provider,
            "unchanged source text",
            perf_counter() - started_at,
        )
    return True


def _queue_smaller_batches(
    pending_batches: list[PendingTranslationBatch],
    current_request: PendingTranslationBatch,
    request_number: int,
    total_batches: int,
    page: PageMetadata,
    prompt: str,
    provider: TranslationProvider,
    reason: str,
    elapsed_seconds: float,
    cause: Exception | None = None,
) -> None:
    batch, batch_number, split_path = current_request
    split_batches = split_translation_batch(batch, page.page, prompt, provider.model)
    if split_batches is None:
        span_id = next(iter(batch.spans))
        error = ValueError(
            f"Page {page.page} span {span_id} could not be processed after "
            f"splitting: {reason}"
        )
        if cause is not None:
            raise error from cause
        raise error

    first, second = split_batches
    logger.warning(
        "Translation request split page: %s batch: %s/%s request: %s "
        "split_path: %s reason: %s elapsed_seconds: %.3f "
        "left_span_ids: %s right_span_ids: %s",
        page.page,
        batch_number,
        total_batches,
        request_number,
        _format_split_path(split_path),
        reason,
        elapsed_seconds,
        list(first.spans),
        list(second.spans),
    )
    pending_batches.append((second, batch_number, split_path + ("right",)))
    pending_batches.append((first, batch_number, split_path + ("left",)))


def run_translate_step(
    run_id: int,
    source_language: str,
    target_language: str,
    *,
    provider: TranslationProvider | None = None,
    model: str = DEFAULT_TRANSLATION_MODEL,
    api_base: str | None = None,
    context_window_tokens: int | None = None,
    max_output_tokens: int | None = None,
    no_cache: bool = False,
    write_artifacts: bool = True,
    run_path: Path | None = None,
    skip_translation: bool = False,
    glossary: Sequence[GlossaryTerm] = (),
) -> TranslationMetadata:
    """Translate a run's OCR pages and persist each page's translation.

    ``glossary`` holds the series terms for this source and target language;
    each page's prompt includes only the terms found on that page.
    """
    with track_token_usage() as token_usage:
        return _run_translate_step(
            run_id,
            source_language,
            target_language,
            provider=provider,
            model=model,
            api_base=api_base,
            context_window_tokens=context_window_tokens,
            max_output_tokens=max_output_tokens,
            no_cache=no_cache,
            write_artifacts=write_artifacts,
            run_path=run_path,
            token_usage=token_usage,
            skip_translation=skip_translation,
            glossary=glossary,
        )


def _run_translate_step(
    run_id: int,
    source_language: str,
    target_language: str,
    *,
    provider: TranslationProvider | None = None,
    model: str = DEFAULT_TRANSLATION_MODEL,
    api_base: str | None = None,
    context_window_tokens: int | None = None,
    max_output_tokens: int | None = None,
    no_cache: bool = False,
    write_artifacts: bool,
    run_path: Path | None,
    token_usage: TokenUsageCollector,
    skip_translation: bool = False,
    glossary: Sequence[GlossaryTerm] = (),
) -> TranslationMetadata:
    translation_provider = provider or TranslationProviderFactory.create(
        TranslationProviderType.LITELLM,
        TranslationProviderConfig(
            model=model,
            api_base=api_base,
            context_window_tokens=context_window_tokens,
            max_output_tokens=max_output_tokens,
        ),
    )
    if (
        translation_provider.max_output_tokens is not None
        and translation_provider.context_window_tokens is not None
        and translation_provider.context_window_tokens
        <= translation_provider.max_output_tokens + CONTEXT_SAFETY_TOKENS
    ):
        raise ValueError(
            "The context window must leave room for input and output tokens"
        )
    started_at = perf_counter()
    active_run_path = run_path or get_processing_run_path(run_id)
    output_file = get_translation_path(active_run_path)
    ocr_step = deserialize_ocr_metadata(
        get_processing_run_step_result(run_id, OCR2PDF_FEATURE_NAME),
        run_id,
    )
    logger.info(
        "Translation started provider: %s model: %s source_language: %s "
        "target_language: %s "
        "pages: %s context_window_tokens: %s max_output_tokens: %s no_cache: %s "
        "glossary_terms: %s",
        translation_provider.name,
        translation_provider.model,
        source_language,
        target_language,
        len(ocr_step.data),
        translation_provider.context_window_tokens,
        translation_provider.max_output_tokens,
        no_cache,
        len(glossary),
    )
    cached_pages = 0
    translated_pages = 0
    step_progress = StepProgress(run_id, RunStep.TRANSLATION, token_usage)
    step_progress.start(len(ocr_step.data))
    try:
        page_sources = get_translation_page_sources(ocr_step.document_id)
        _validate_translation_sources(ocr_step, page_sources)
        normalized_source_language, normalized_target_language, language_id = (
            _normalize_translation_languages(source_language, target_language)
        )
        pages, cached_pages, translated_pages = _translate_run_pages(
            ocr_step.data,
            page_sources,
            language_id,
            normalized_source_language,
            normalized_target_language,
            translation_provider,
            no_cache,
            skip_translation=skip_translation,
            glossary=glossary,
            step_progress=step_progress,
        )

        result = write_translation_metadata(
            output_file,
            translation_provider.model,
            source_language,
            target_language,
            perf_counter() - started_at,
            cached_pages,
            translated_pages,
            pages,
            write_artifact=write_artifacts,
            token_usage=token_usage.snapshot(),
        )
    except Exception as error:
        failure_detail = (
            str(error)
            if isinstance(error, TranslationRequestError)
            else type(error).__name__
        )
        write_translation_step_report(
            run_id,
            output_file,
            perf_counter() - started_at,
            False,
            [failure_detail],
            cached_pages,
            translated_pages,
            token_usage=token_usage.snapshot(),
            write_artifacts=write_artifacts,
        )
        step_progress.fail(error)
        raise
    write_translation_step_report(
        run_id,
        output_file,
        result.duration_seconds,
        result.success,
        result.error_list,
        result.cached_pages,
        result.translated_pages,
        result=result,
        token_usage=token_usage.snapshot(),
        write_artifacts=write_artifacts,
    )
    step_progress.complete()
    logger.info(
        "Translation completed pages: %s cached_pages: %s translated_pages: %s "
        "elapsed_seconds: %.3f output: %s",
        len(pages),
        cached_pages,
        translated_pages,
        result.duration_seconds,
        output_file.as_posix(),
    )
    return result


def _validate_translation_sources(
    ocr_step: Ocr2PdfMetadata,
    page_sources: dict[int, TranslationPageSource],
) -> None:
    if not ocr_step.success:
        raise ValueError("OCR run did not succeed and cannot be translated")
    missing_pages = [page.page for page in ocr_step.data if page.page not in page_sources]
    if missing_pages:
        raise RuntimeError(
            "OCR page records are missing for pages: "
            + ", ".join(str(page) for page in missing_pages)
        )
    ineligible_pages = [
        page.page
        for page in ocr_step.data
        if page.page in ocr_step.low_confidence_pages
    ]
    if ineligible_pages:
        raise ValueError(
            "OCR pages are not eligible for translation: "
            + ", ".join(str(page) for page in ineligible_pages)
        )


def _normalize_translation_languages(
    source_language: str,
    target_language: str,
) -> tuple[str, str, int]:
    normalized_target_language = target_language.strip().casefold()
    language_id = get_target_language_id(normalized_target_language)
    normalized_source_language = normalize_source_language(source_language)
    return normalized_source_language, normalized_target_language, language_id


def _translate_run_pages(
    source_pages: list[PageMetadata],
    page_sources: dict[int, TranslationPageSource],
    language_id: int,
    source_language: str,
    target_language: str,
    provider: TranslationProvider,
    no_cache: bool,
    *,
    skip_translation: bool = False,
    glossary: Sequence[GlossaryTerm] = (),
    step_progress: StepProgress | None = None,
) -> tuple[list[TranslatedPageMetadata], int, int]:
    pages: list[TranslatedPageMetadata] = []
    cached_pages = 0
    translated_pages = 0
    for index, page in enumerate(source_pages):
        if skip_translation:
            # The translation table is neither read nor written for skipped pages.
            logger.info("Translation skipped page: %s", page.page)
            pages.append(_build_translated_page(page, {}, {}))
            if step_progress is not None:
                step_progress.complete_page(page.page)
            continue
        translated_page, was_cached = _translate_run_page(
            page,
            page_sources[page.page],
            language_id,
            source_language,
            target_language,
            provider,
            no_cache,
            progress=len(pages) + 1,
            total_pages=len(source_pages),
            glossary=glossary,
            prepared=prepare_page(
                page,
                _adjacent_page(source_pages, index, -1),
                _adjacent_page(source_pages, index, 1),
            ),
        )
        pages.append(translated_page)
        if was_cached:
            cached_pages += 1
        else:
            translated_pages += 1
        if step_progress is not None:
            step_progress.complete_page(page.page, cached=was_cached)
    return pages, cached_pages, translated_pages


def _adjacent_page(
    pages: Sequence[PageMetadata], index: int, step: int
) -> PageMetadata | None:
    """Return the page before or after another, if this run holds it."""
    position = index + step
    if not 0 <= position < len(pages):
        return None
    page = pages[position]
    return page if page.page == pages[index].page + step else None


def _translate_run_page(
    page: PageMetadata,
    source_page: TranslationPageSource,
    language_id: int,
    source_language: str,
    target_language: str,
    provider: TranslationProvider,
    no_cache: bool,
    *,
    progress: int,
    total_pages: int,
    glossary: Sequence[GlossaryTerm] = (),
    prepared: PreparedPage | None = None,
) -> tuple[TranslatedPageMetadata, bool]:
    page_started_at = perf_counter()
    prepared = prepared or prepare_page(page)
    page_terms = select_page_terms(glossary, (span.text for span in page.text))
    logger.info(
        "Translation page started page: %s spans: %s glossary_terms: %s",
        page.page,
        len(page.text),
        len(page_terms),
    )
    key = TranslationKey(
        page_id=source_page.id,
        language_id=language_id,
        source_language=source_language,
        source_sha256=hash_translation_source(page),
        provider_sha256=provider.cache_identity,
        llm_model=provider.model,
        prompt_version=guarded_prompt_version(
            glossary_prompt_version(
                document_prompt_version(TRANSLATION_PROMPT_VERSION, prepared), page_terms
            ),
            bool(instruction_span_ids(span.text for span in prepared.page.text)),
        ),
    )
    cached_translation = None if no_cache else get_completed_translation(key)
    if cached_translation is not None:
        cached_page = _restore_cached_page(page, cached_translation.span_translations)
        if cached_page is not None:
            logger.info(
                "Translation page reused page: %s progress: %s/%s",
                page.page,
                progress,
                total_pages,
            )
            return cached_page, True

    translated_page = _translate_and_save_page(
        key, page, source_language, target_language, provider, page_terms, prepared
    )
    logger.info(
        "Translation page completed page: %s elapsed_seconds: %.3f progress: %s/%s",
        page.page,
        perf_counter() - page_started_at,
        progress,
        total_pages,
    )
    return translated_page, False


def _translate_and_save_page(
    key: TranslationKey,
    page: PageMetadata,
    source_language: str,
    target_language: str,
    provider: TranslationProvider,
    glossary_terms: Sequence[GlossaryTerm] = (),
    prepared: PreparedPage | None = None,
) -> TranslatedPageMetadata:
    begin_translation(key)
    try:
        translated_page = _translate_page(
            page, source_language, target_language, provider, glossary_terms, prepared
        )
        save_translation(key, translated_page)
    except Exception as error:
        failure_detail = (
            str(error)
            if isinstance(error, TranslationRequestError)
            else type(error).__name__
        )
        try:
            fail_translation(key, failure_detail)
        except psycopg2.Error:
            logger.exception("Failed to store translation failure")
        raise
    return translated_page
