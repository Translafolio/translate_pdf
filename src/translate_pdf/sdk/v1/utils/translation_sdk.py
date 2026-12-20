"""Synchronous translation entry point for SDK consumers."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from translate_pdf.ocr2pdf.model.metadata import Ocr2PdfMetadata
from translate_pdf.ocr2pdf.model.text_region_kind import TextRegionKind
from translate_pdf.ocr2pdf.ocr2pdf import run_ocr2pdf_step
from translate_pdf.ocr2pdf.providers.ocr_provider_factory import OcrProviderFactory
from translate_pdf.shared.config.database import DatabaseConfig
from translate_pdf.shared.database.model.connection_provider import (
    ConnectionProvider,
    Psycopg2ConnectionPool,
)
from translate_pdf.shared.database.model.constant import CACHE_USE_INTERVAL
from translate_pdf.shared.database.utils.cache_repository import (
    delete_cached_results,
    delete_unused_results,
)
from translate_pdf.shared.database.utils.cache_scope import use_cache_scope
from translate_pdf.shared.database.utils.connection_provider import (
    as_connection_provider,
)
from translate_pdf.shared.database.utils.connection_scope import use_connection_provider
from translate_pdf.shared.database.utils.glossary_repository import (
    load_glossary_source_terms,
    load_glossary_terms,
    save_glossary_term,
)
from translate_pdf.shared.database.utils.series_repository import (
    assign_document_series,
    list_series,
)
from translate_pdf.shared.database.utils.series_repository import (
    save_series as store_series,
)
from translate_pdf.shared.database.utils.text2pdf_repository import save_cached_pdf
from translate_pdf.shared.file_context.model.file_context import FileContext
from translate_pdf.shared.glossary.model.glossary_term import GlossaryTerm
from translate_pdf.shared.glossary.model.glossary_term_kind import GlossaryTermKind
from translate_pdf.shared.glossary.utils.glossary_prompt import (
    hash_glossary,
    hash_source_terms,
)
from translate_pdf.shared.language.model.language import Language
from translate_pdf.shared.litellm.model.llm_config import LlmConfig
from translate_pdf.shared.pdf.model.constant import (
    MAX_PDF_SIZE_BYTES,
    MAX_PDF_SIZE_MIB,
)
from translate_pdf.shared.pdf.model.pdf_validation_error import PdfValidationError
from translate_pdf.shared.pdf.utils.page_selection import select_pdf_pages
from translate_pdf.shared.pdf.utils.validation import validate_pdf
from translate_pdf.shared.progress.model.run_event import (
    RunEvent,
    RunEventKind,
    RunEventListener,
)
from translate_pdf.shared.progress.utils.run_progress import (
    report_event,
    use_event_listener,
)
from translate_pdf.shared.series.model.series_match import SeriesMatch
from translate_pdf.shared.series.utils.series_match import find_series_by_name
from translate_pdf.shared.series.utils.series_resolution import (
    match_series_from_page_text,
    resolve_document_series,
)
from translate_pdf.text2pdf.model.rendered_pdf import RenderedPdf
from translate_pdf.text2pdf.text2pdf import run_text2pdf_step
from translate_pdf.text2pdf.utils.final_pdf_cache import (
    build_final_pdf_cache_settings,
    hash_final_pdf_cache_settings,
    load_cached_final_pdf,
)
from translate_pdf.translate.model.metadata import TranslationMetadata
from translate_pdf.translate.providers.translation_provider_factory import (
    TranslationProviderFactory,
)
from translate_pdf.translate.translate import run_translate_step

from ..model.sdk_config import SdkConfig
from ..model.translation_result import TranslationResult


class TranslationSDK:
    """Run one PDF translation synchronously with a host-owned database.

    The host owns request isolation, scheduling, original document retention,
    schema deployment, and any retry policy.
    """

    def __init__(
        self,
        database: DatabaseConfig | ConnectionProvider | Psycopg2ConnectionPool,
        config: SdkConfig | None = None,
    ) -> None:
        """Create an SDK client from direct settings or a caller-owned provider.

        Args:
            database: Direct PostgreSQL settings, a connection provider, or a
                psycopg2 pool owned by the consuming application.
            config: OCR, translation, language, and rendering settings. Defaults
                to ``SdkConfig()`` when omitted.
        """
        self._connection_provider = as_connection_provider(database)
        self._config = config or SdkConfig()

    def translate(
        self,
        source_pdf: bytes | Path,
        *,
        file_name: str | None = None,
        artifact_directory: Path | None = None,
        write_artifacts: bool = False,
        on_event: RunEventListener | None = None,
    ) -> TranslationResult:
        """Translate one PDF and return its bytes; no job is scheduled.

        When ``artifact_directory`` is supplied, the run report and rendered
        output are retained there. ``write_artifacts`` also retains the OCR and
        translation step artifacts in that directory.

        Args:
            source_pdf: PDF bytes or a path to a PDF readable by this process.
            file_name: Optional PDF filename when ``source_pdf`` is bytes.
            artifact_directory: Optional directory for exported run artifacts.
            write_artifacts: Whether to retain intermediate OCR and translation
                artifacts; requires ``artifact_directory``.
            on_event: Optional function called with each ``RunEvent``, in order
                and from the calling thread. An exception it raises stops the
                translation.

        Returns:
            The rendered PDF bytes, page count, cache status, and database IDs.

        Raises:
            ValueError: If arguments conflict or the filename is invalid.
            TypeError: If the input is not bytes or a ``pathlib.Path``.
        """
        if write_artifacts and artifact_directory is None:
            raise ValueError("artifact_directory is required when writing artifacts")
        with TemporaryDirectory(prefix="translate-pdf-sdk-") as temporary_directory:
            workspace = Path(temporary_directory)
            input_path = self._prepare_input(source_pdf, workspace, file_name)
            validate_pdf(input_path)
            if self._config.pages is not None:
                input_path = select_pdf_pages(
                    input_path, self._config.pages, workspace / "selected"
                )
                validate_pdf(input_path)
            run_path = artifact_directory or workspace / "run"
            run_path.mkdir(parents=True, exist_ok=True)
            output_directory = workspace / "output"
            output_directory.mkdir()
            file_context = FileContext(
                name=input_path.stem,
                input_file_path=input_path,
                output_path=output_directory,
            )

            with (
                use_connection_provider(self._connection_provider),
                use_cache_scope(self._config.cache_scope),
                use_event_listener(_with_source_pages(on_event, self._config.pages)),
            ):
                may_guess_series = self._config.guess_series
                series_match = (
                    resolve_document_series(input_path, self._config.series)
                    if may_guess_series or self._config.series is not None
                    else None
                )
                glossary = self._load_glossary(series_match)
                ocr_terms = self._load_ocr_terms(series_match)
                config_summary = _sdk_config_summary(
                    self._config,
                    file_context.name,
                    write_artifacts,
                    series_match,
                    (len(glossary), len(ocr_terms)),
                )
                cache_settings = build_final_pdf_cache_settings(
                    input_path,
                    self._config,
                    self._config.pages,
                )
                if glossary or ocr_terms:
                    # Added only when set, so documents without one keep their keys.
                    cache_settings["glossary"] = {
                        "translation": hash_glossary(glossary),
                        "ocr": hash_source_terms(ocr_terms),
                    }
                if not may_guess_series:
                    # A PDF stored under the usual key may have used a glossary that
                    # was guessed from a title logo, after the key was built.
                    cache_settings["guess_series"] = False
                if self._config.cache_scope is not None:
                    cache_settings["cache_scope"] = self._config.cache_scope
                cache_key = hash_final_pdf_cache_settings(cache_settings)
                if not self._config.no_cache:
                    cached = load_cached_final_pdf(cache_key)
                    if cached is not None:
                        report_event(
                            RunEvent(
                                RunEventKind.CACHE_HIT,
                                completed_pages=cached.page_count,
                                cached_pages=cached.page_count,
                                total_pages=cached.page_count,
                            )
                        )
                        return TranslationResult(
                            content=cached.content,
                            page_count=cached.page_count,
                            document_id=None,
                            run_id=None,
                            cache_hit=True,
                            cache_key=cache_key,
                        )

                ocr_result = self._run_ocr(
                    file_context,
                    run_path,
                    config_summary,
                    write_artifacts,
                    ocr_terms,
                )
                if series_match is None and may_guess_series:
                    series_match = _match_series_from_logos(ocr_result)
                    glossary = self._load_glossary(series_match)
                if series_match is not None:
                    assign_document_series(ocr_result.document_id, series_match)
                self._run_translation(ocr_result, run_path, write_artifacts, glossary)
                rendered_pdf: RenderedPdf | None = None

                def persist_pdf(rendered: RenderedPdf) -> None:
                    """Store generated PDF bytes and capture the call result."""
                    nonlocal rendered_pdf
                    save_cached_pdf(
                        cache_key,
                        ocr_result.run_id,
                        cache_settings,
                        rendered.content,
                        rendered.page_count,
                    )
                    rendered_pdf = rendered

                text2pdf_config = self._config.text2pdf
                if self._config.skip_translation:
                    # Unchanged pages are normally preserved; draw them to show placement.
                    text2pdf_config = replace(text2pdf_config, redraw_unchanged=True)
                run_text2pdf_step(
                    ocr_result.run_id,
                    text2pdf_config,
                    self._config.translation,
                    layout_config=self._config.ocr.llm_ocr,
                    document_type=self._config.ocr.document_type,
                    on_rendered_pdf=persist_pdf,
                    write_artifacts=write_artifacts,
                    run_path=run_path,
                    source_pdf_path=input_path,
                )
                completed_pdf = cast(RenderedPdf, rendered_pdf)
                return TranslationResult(
                    content=completed_pdf.content,
                    page_count=completed_pdf.page_count,
                    document_id=ocr_result.document_id,
                    run_id=ocr_result.run_id,
                    cache_hit=False,
                    cache_key=cache_key,
                )

    def load_pdf(self, cache_key: str) -> bytes | None:
        """Return a stored translated PDF, or None when it is missing or damaged.

        Args:
            cache_key: The ``cache_key`` of an earlier ``TranslationResult``.
        """
        with use_connection_provider(self._connection_provider):
            cached = load_cached_final_pdf(cache_key)
        return None if cached is None else cached.content

    def delete_cache_scope(self, cache_scope: str) -> None:
        """Delete everything that runs with this ``cache_scope`` stored.

        This removes their documents with all pages, translations and PDFs. Series
        and glossaries belong to no scope and stay. No run may be using the scope.
        """
        with use_connection_provider(self._connection_provider):
            delete_cached_results(cache_scope)

    def delete_unused_cache(self, unused_for: timedelta) -> int:
        """Delete cached results that were not used for a while, of every cache scope.

        Translating a PDF again and loading its stored result both count as use, which
        is recorded once a day. A document is deleted with all pages, translations and
        PDFs. Series and glossaries stay. Runs may be active meanwhile.

        Args:
            unused_for: How long a result must have been unused. More than a day.

        Returns:
            How many documents were deleted.

        Raises:
            ValueError: If ``unused_for`` is a day or less.
        """
        if unused_for <= CACHE_USE_INTERVAL:
            raise ValueError("unused_for must be more than a day")
        with use_connection_provider(self._connection_provider):
            return delete_unused_results(unused_for)

    def save_series(self, title: str, aliases: Sequence[str] = ()) -> None:
        """Register a series, or add alternative titles to a registered one.

        Aliases help recognize the series from PDF titles and file names, for
        example ``("ワンピース", "원피스", "航海王")`` for ``One Piece``.

        Raises:
            ValueError: If the title or an alias is blank or too long.
        """
        with use_connection_provider(self._connection_provider):
            store_series(title, aliases)

    def save_glossary_term(
        self,
        series: str,
        source_language: Language,
        source_term: str,
        translations: Mapping[Language, str],
        kind: GlossaryTermKind = GlossaryTermKind.OTHER,
    ) -> None:
        """Store a series term and the translation to use in each target language.

        Translation prompts include the term only on pages where it appears,
        in documents of that series and source language.

        Args:
            series: Series title or alias; an unknown series is registered.
            source_language: Language the term is written in.
            source_term: The term as printed, such as ``エルバフ``.
            translations: Translation per target language, such as
                ``{Language.SPANISH: "Elbaf"}``.
            kind: What the term names.

        Raises:
            ValueError: If a value is blank or too long, or a target language is
                not registered.
        """
        with use_connection_provider(self._connection_provider):
            stored = find_series_by_name(series, list_series()) or store_series(series)
            save_glossary_term(
                stored.id,
                source_language.value,
                source_term,
                {language.value: text for language, text in translations.items()},
                kind,
            )

    def _load_glossary(self, series_match: SeriesMatch | None) -> tuple[GlossaryTerm, ...]:
        """Return the series glossary for the configured languages."""
        if series_match is None or self._config.skip_translation:
            return ()
        return load_glossary_terms(
            series_match.series.id,
            self._config.source_language or self._config.ocr.ocr_language.value,
            self._config.target_language,
        )

    def _load_ocr_terms(self, series_match: SeriesMatch | None) -> tuple[str, ...]:
        """Return the series terms in the source language, for OCR."""
        if series_match is None:
            return ()
        return load_glossary_source_terms(
            series_match.series.id,
            self._config.source_language or self._config.ocr.ocr_language.value,
        )

    def _prepare_input(
        self,
        source_pdf: bytes | Path,
        workspace: Path,
        file_name: str | None,
    ) -> Path:
        """Return a validated source path, staging byte input in the workspace."""
        if isinstance(source_pdf, Path):
            if file_name is not None:
                raise ValueError("file_name is only used when source_pdf is bytes")
            return source_pdf.resolve()
        if len(source_pdf) > MAX_PDF_SIZE_BYTES:
            raise PdfValidationError(
                f"Input PDF exceeds the {MAX_PDF_SIZE_MIB} MiB size limit"
            )
        input_name = Path(file_name or "document.pdf").name
        if not input_name or not input_name.casefold().endswith(".pdf"):
            raise ValueError("file_name must end with .pdf")
        input_path = workspace / input_name
        input_path.write_bytes(source_pdf)
        return input_path

    def _run_ocr(
        self,
        file_context: FileContext,
        run_path: Path,
        config_summary: dict[str, object],
        write_artifacts: bool,
        glossary_terms: Sequence[str] = (),
    ) -> Ocr2PdfMetadata:
        """Run OCR and persist its result under the active connection provider."""
        provider = OcrProviderFactory.create(
            self._config.ocr_provider,
            self._config.ocr.llm_ocr,
            glossary_terms,
        )
        result = run_ocr2pdf_step(
            file_context,
            self._config.ocr,
            provider,
            no_cache=self._config.no_cache,
            write_artifacts=write_artifacts,
            run_path=run_path,
            app_config_summary=config_summary,
            persist_source_path=False,
            persist_run_path=False,
            glossary_terms=glossary_terms,
        )
        if not result.success:
            raise RuntimeError("OCR step failed")
        return result

    def _run_translation(
        self,
        ocr_result: Ocr2PdfMetadata,
        run_path: Path,
        write_artifacts: bool,
        glossary: Sequence[GlossaryTerm] = (),
    ) -> TranslationMetadata:
        """Run translation for the OCR output and return its persisted metadata."""
        provider = TranslationProviderFactory.create(
            self._config.translation_provider,
            self._config.translation,
        )
        return run_translate_step(
            ocr_result.run_id,
            self._config.source_language or self._config.ocr.ocr_language.value,
            self._config.target_language,
            provider=provider,
            no_cache=self._config.no_cache,
            write_artifacts=write_artifacts,
            run_path=run_path,
            skip_translation=self._config.skip_translation,
            glossary=glossary,
        )


def _with_source_pages(
    listener: RunEventListener | None, pages: Sequence[int] | None
) -> RunEventListener | None:
    """Report selected pages by their number in the source PDF.

    The steps only see a PDF of the selected pages, which they count from 1.
    """
    if listener is None or pages is None:
        return listener
    selected = sorted(set(pages))

    def report(event: RunEvent) -> None:
        """Pass an event on with the page number the host knows."""
        if event.page is not None:
            event = replace(event, page=selected[event.page - 1])
        listener(event)

    return report


def _match_series_from_logos(ocr_result: Ocr2PdfMetadata) -> SeriesMatch | None:
    """Identify the series from title logos read by OCR, when nothing else did."""
    return match_series_from_page_text(
        span.text
        for page in ocr_result.data
        for span in page.text
        if span.kind is TextRegionKind.LOGO
    )


def _sdk_config_summary(
    config: SdkConfig,
    document_name: str,
    write_artifacts: bool,
    series_match: SeriesMatch | None = None,
    glossary_counts: tuple[int, int] = (0, 0),
) -> dict[str, object]:
    """Build public run settings for persisted metadata without secrets."""
    def llm_summary(value: LlmConfig | None) -> dict[str, object] | None:
        """Return public model settings when a rendering model is configured."""
        return None if value is None else value.public_settings

    return {
        "document": {
            "name": document_name,
            "type": config.ocr.document_type.value,
            "sourceLanguage": config.source_language or config.ocr.ocr_language.value,
            "targetLanguage": config.target_language,
            "pages": None if config.pages is None else sorted(set(config.pages)),
        },
        "series": None
        if series_match is None
        else {
            "title": series_match.series.title,
            "source": series_match.source.value,
            "score": round(series_match.score, 4),
            "glossaryTerms": glossary_counts[0],
            "ocrTerms": glossary_counts[1],
        },
        "noCache": config.no_cache,
        "writeArtifacts": write_artifacts,
        "ocr": {
            "provider": config.ocr_provider.value,
            "language": config.ocr.ocr_language.value,
            "dpi": config.ocr.ocr_dpi.name.casefold(),
            "llm": config.ocr.llm_ocr.public_settings,
        },
        "translation": {
            "skipped": config.skip_translation,
            "provider": config.translation_provider.value,
            **config.translation.public_settings,
        },
        "text2pdf": {
            "llm": llm_summary(config.text2pdf.llm),
            "layout": llm_summary(config.text2pdf.layout),
            "fontSelection": llm_summary(config.text2pdf.font_selection),
            "preserveStyle": config.text2pdf.preserve_style,
            "fontFamily": config.text2pdf.font_family,
            "fontSize": config.text2pdf.font_size,
        },
    }
