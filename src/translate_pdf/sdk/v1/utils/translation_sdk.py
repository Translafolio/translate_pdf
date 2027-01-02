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
from translate_pdf.ocr2pdf.utils.page_text import build_plain_page_text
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
from translate_pdf.shared.database.utils.document_repository import sha256_file
from translate_pdf.shared.database.utils.glossary_repository import (
    list_glossary_entries,
    load_glossary_source_terms,
    load_glossary_terms,
    save_glossary_term,
)
from translate_pdf.shared.database.utils.series_repository import (
    assign_document_series,
    list_series,
    list_series_entries,
)
from translate_pdf.shared.database.utils.series_repository import (
    save_series as store_series,
)
from translate_pdf.shared.database.utils.text2pdf_repository import save_cached_pdf
from translate_pdf.shared.document.utils.text_markup import plain_text
from translate_pdf.shared.file_context.model.file_context import FileContext
from translate_pdf.shared.glossary.model.glossary_entry import GlossaryEntry
from translate_pdf.shared.glossary.model.glossary_term import GlossaryTerm
from translate_pdf.shared.glossary.model.glossary_term_kind import GlossaryTermKind
from translate_pdf.shared.glossary.utils.glossary_prompt import (
    hash_glossary,
    hash_source_terms,
)
from translate_pdf.shared.language.model.language import Language
from translate_pdf.shared.litellm.model.llm_config import LlmConfig
from translate_pdf.shared.litellm.utils.token_usage import track_token_usage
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
    RunStep,
)
from translate_pdf.shared.progress.utils.run_progress import (
    StepProgress,
    report_event,
    use_event_listener,
)
from translate_pdf.shared.series.model.series_entry import SeriesEntry
from translate_pdf.shared.series.model.series_match import SeriesMatch
from translate_pdf.shared.series.utils.series_match import find_series_by_name
from translate_pdf.shared.series.utils.series_resolution import (
    match_series_from_page_text,
    resolve_document_series,
)
from translate_pdf.text2pdf.model.rendered_pdf import RenderedPdf
from translate_pdf.text2pdf.model.rendered_run import RenderedRun
from translate_pdf.text2pdf.text2pdf import run_text2pdf_step
from translate_pdf.text2pdf.utils.edited_marks import restore_marks
from translate_pdf.text2pdf.utils.error_details import describe_text2pdf_error
from translate_pdf.text2pdf.utils.final_pdf_cache import (
    build_final_pdf_cache_settings,
    hash_final_pdf_cache_settings,
    load_cached_final_pdf,
)
from translate_pdf.text2pdf.utils.page_replacement import replace_pages
from translate_pdf.text2pdf.utils.render_pdf import render_translated_pdf
from translate_pdf.text2pdf.utils.rendered_run import (
    load_rendered_run,
    load_rendered_translation,
)
from translate_pdf.text2pdf.utils.text_edits import apply_text_edits, keep_pages
from translate_pdf.translate.model.metadata import TranslationMetadata
from translate_pdf.translate.providers.translation_provider_factory import (
    TranslationProviderFactory,
)
from translate_pdf.translate.translate import run_translate_step

from ..model.sdk_config import SdkConfig
from ..model.text_block import TextBlock
from ..model.text_edit import TextEdit
from ..model.text_extraction import PageText, TextExtraction
from ..model.translation_result import TranslationResult
from .manual_boxes import manual_boxes_by_page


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
            file_context = self._stage_document(source_pdf, workspace, file_name)
            input_path = file_context.input_file_path
            run_path = artifact_directory or workspace / "run"
            run_path.mkdir(parents=True, exist_ok=True)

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

    def extract_text(
        self,
        source_pdf: bytes | Path,
        *,
        file_name: str | None = None,
        on_event: RunEventListener | None = None,
    ) -> TextExtraction:
        """Return the text of a PDF, without translating or rendering it.

        Only the OCR step runs, and reports its events. It shares its cached pages
        with translations that read the same pages with the same OCR settings,
        ``series`` and cache scope. A series is never guessed, so a translation that
        used the glossary of a guessed one reads its pages again. Nothing is read
        from or added to the stored PDFs.

        Args:
            source_pdf: PDF bytes or a path to a PDF readable by this process.
            file_name: Optional PDF filename when ``source_pdf`` is bytes.
            on_event: Optional function called with each ``RunEvent``, in order
                and from the calling thread. An exception it raises stops the
                extraction.

        Returns:
            The text of every page that ``pages`` selects.

        Raises:
            ValueError: If the filename is invalid.
            TypeError: If the input is not bytes or a ``pathlib.Path``.
        """
        cached_pages = 0

        def report(event: RunEvent) -> None:
            """Keep the number of cached pages and pass the event on."""
            nonlocal cached_pages
            if event.kind is RunEventKind.STEP_COMPLETED:
                cached_pages = event.cached_pages or 0
            if on_event is not None:
                on_event(event)

        with TemporaryDirectory(prefix="translate-pdf-sdk-") as temporary_directory:
            workspace = Path(temporary_directory)
            file_context = self._stage_document(source_pdf, workspace, file_name)
            run_path = workspace / "run"
            run_path.mkdir()
            with (
                use_connection_provider(self._connection_provider),
                use_cache_scope(self._config.cache_scope),
                use_event_listener(_with_source_pages(report, self._config.pages)),
            ):
                series_match = (
                    None
                    if self._config.series is None
                    else resolve_document_series(
                        file_context.input_file_path, self._config.series
                    )
                )
                ocr_terms = self._load_ocr_terms(series_match)
                config_summary = _sdk_config_summary(
                    self._config,
                    file_context.name,
                    write_artifacts=False,
                    series_match=series_match,
                    glossary_counts=(0, len(ocr_terms)),
                )
                # Settings of the steps that this run does not have.
                del config_summary["translation"], config_summary["text2pdf"]
                ocr_result = self._run_ocr(
                    file_context, run_path, config_summary, False, ocr_terms
                )
                if series_match is not None:
                    assign_document_series(ocr_result.document_id, series_match)
        return TextExtraction(
            pages=tuple(
                PageText(
                    page=_source_page(page.page, self._config.pages),
                    text=build_plain_page_text(page),
                )
                for page in ocr_result.data
            ),
            run_id=ocr_result.run_id,
            cached_pages=cached_pages,
        )

    def load_pdf(self, cache_key: str) -> bytes | None:
        """Return a stored translated PDF, or None when it is missing or damaged.

        Args:
            cache_key: The ``cache_key`` of an earlier ``TranslationResult``.
        """
        with (
            use_connection_provider(self._connection_provider),
            use_cache_scope(self._config.cache_scope),
        ):
            cached = load_cached_final_pdf(cache_key)
        return None if cached is None else cached.content

    def load_text_blocks(
        self, cache_key: str, page: int | None = None
    ) -> tuple[TextBlock, ...] | None:
        """Return the text blocks a stored PDF shows, in page and reading order.

        A client with a ``cache_scope`` only finds the PDFs of that scope. One without
        finds those of every scope, so check first whose PDF it is. A rerun with ``no_cache`` stores its PDF under the same key, and from then on
        its blocks are returned.

        Args:
            cache_key: The ``cache_key`` of an earlier ``TranslationResult``.
            page: Only this 1-based page of the source PDF, which has no blocks when
                the run did not translate it. Only that page is read from the
                database. None returns every page.

        Returns:
            The blocks, or None when no PDF is stored under the key.
        """
        with (
            use_connection_provider(self._connection_provider),
            use_cache_scope(self._config.cache_scope),
        ):
            stored = load_rendered_translation(cache_key, page)
        if stored is None:
            return None
        pages, translation = stored
        return tuple(
            TextBlock(
                page=pages.source_page(translated_page.page),
                index=index,
                source_text=span.translation.source_text,
                translation=span.translation.translation,
                x=span.bounding_box.x,
                y=span.bounding_box.y,
                width=span.bounding_box.width,
                height=span.bounding_box.height,
            )
            for translated_page in translation.data
            for index, span in enumerate(translated_page.text)
        )

    def render_pdf(
        self,
        source_pdf: bytes | Path,
        cache_key: str,
        edits: Sequence[TextEdit] = (),
        *,
        pages: Sequence[int] | None = None,
        base_pdf: bytes | None = None,
        file_name: str | None = None,
        on_event: RunEventListener | None = None,
    ) -> RenderedPdf:
        """Render a stored translation again, with some blocks' text replaced.

        Neither the edits nor the PDF are stored, so the cached PDF and later runs
        keep the machine translation. The positions that a layout model chooses are
        cached, as in any run. A client with a ``cache_scope`` only finds the PDFs of that
        scope; one without finds those of every scope. The rendering settings, model and
        cache scope come from this client's config, so pass the run's own. The
        pages that the run translated are selected from ``source_pdf`` again.

        Only the rendering step runs, and reports its events. Its ``total_pages``
        is the number of pages rendered.

        Args:
            source_pdf: The PDF that was translated, as bytes or a path.
            cache_key: The ``cache_key`` of the earlier ``TranslationResult``.
            edits: Text to draw instead of the machine translation of some blocks.
            pages: 1-based source pages to render. Other pages are copied from
                ``base_pdf``. None renders every page and ignores ``base_pdf``.
            base_pdf: The PDF to copy the other pages from, such as an earlier
                result of this method. None uses the stored PDF.
            file_name: Optional PDF filename when ``source_pdf`` is bytes.
            on_event: Optional function called with each ``RunEvent``.

        Returns:
            The whole rendered PDF.

        Raises:
            LookupError: If no PDF is stored under the key.
            ValueError: If ``source_pdf`` is not the PDF that was translated, a page
                was not translated by the run, an edit names a block that does not
                exist or whose source text differs, or ``base_pdf`` has another
                number of pages.
        """
        with TemporaryDirectory(prefix="translate-pdf-sdk-") as temporary_directory:
            workspace = Path(temporary_directory)
            input_path = self._prepare_input(source_pdf, workspace, file_name)
            validate_pdf(input_path)
            with (
                use_connection_provider(self._connection_provider),
                use_cache_scope(self._config.cache_scope),
            ):
                run = load_rendered_run(cache_key)
                if run is None:
                    raise LookupError("No PDF is stored under this cache key")
                if pages is not None and base_pdf is None:
                    stored = load_cached_final_pdf(cache_key)
                    if stored is None:
                        raise LookupError("No PDF is stored under this cache key")
                    base_pdf = stored.content
            selected_pages = run.pages.selected_pages
            if selected_pages is not None:
                input_path = select_pdf_pages(
                    input_path, selected_pages, workspace / "selected"
                )
                validate_pdf(input_path)
            if sha256_file(input_path).hex() != run.source_sha256:
                raise ValueError("The source PDF is not the one that was translated")
            translation = apply_text_edits(run.translation, _edits_by_span(run, edits))
            ocr = run.ocr
            step_pages = _step_pages(run, pages)
            if step_pages is not None:
                ocr, translation = keep_pages(ocr, translation, step_pages)
            output_directory = workspace / "output"
            output_directory.mkdir()
            text2pdf_config = self._config.text2pdf
            if self._config.skip_translation:
                text2pdf_config = replace(text2pdf_config, redraw_unchanged=True)
            with (
                use_connection_provider(self._connection_provider),
                use_cache_scope(self._config.cache_scope),
                use_event_listener(_with_source_pages(on_event, selected_pages)),
                track_token_usage() as token_usage,
            ):
                progress = StepProgress(run.run_id, RunStep.RENDERING, token_usage)
                progress.start(len(translation.data))
                try:
                    rendered = render_translated_pdf(
                        input_path,
                        output_directory / input_path.name,
                        ocr,
                        translation,
                        text2pdf_config,
                        self._config.translation,
                        document_type=self._config.ocr.document_type,
                        layout_config=self._config.ocr.llm_ocr,
                        manual_boxes=manual_boxes_by_page(run, edits),
                        on_page_plan=lambda page, _: progress.complete_page(page),
                    )
                    if step_pages is not None and base_pdf is not None:
                        rendered = replace_pages(
                            base_pdf, rendered.content, step_pages
                        )
                except Exception as error:
                    failure = describe_text2pdf_error(error, phase="render PDF")
                    progress.fail(error, error_type=failure.error_type)
                    raise
                progress.complete()
                return rendered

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

    def list_series(
        self, search: str | None = None, limit: int = 50, offset: int = 0
    ) -> tuple[SeriesEntry, ...]:
        """Return a page of the registered series, by title.

        Series are shared by everyone who uses the database, whatever their
        ``cache_scope``. Don't show them to users who must not see the titles that
        others registered.

        Args:
            search: Text that the title or an alias must contain, in any case.
            limit: Most series to return.
            offset: How many series to skip.

        Raises:
            ValueError: If the limit is below 1 or the offset is negative.
        """
        _check_page(limit, offset)
        with use_connection_provider(self._connection_provider):
            return tuple(list_series_entries(search, limit, offset))

    def list_glossary_terms(
        self, series: str, search: str | None = None, limit: int = 50, offset: int = 0
    ) -> tuple[GlossaryEntry, ...] | None:
        """Return a page of the terms of a series, or None for an unknown series.

        Like series, terms are shared by everyone who uses the database, whatever
        their ``cache_scope``.

        Args:
            series: Series title or alias.
            search: Text that the term or a translation must contain, in any case.
            limit: Most terms to return.
            offset: How many terms to skip.

        Raises:
            ValueError: If the limit is below 1 or the offset is negative.
        """
        _check_page(limit, offset)
        with use_connection_provider(self._connection_provider):
            stored = find_series_by_name(series, list_series())
            if stored is None:
                return None
            return tuple(list_glossary_entries(stored.id, search, limit, offset))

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

    def _stage_document(
        self, source_pdf: bytes | Path, workspace: Path, file_name: str | None
    ) -> FileContext:
        """Validate the input and return the selected pages of it for the steps."""
        input_path = self._prepare_input(source_pdf, workspace, file_name)
        validate_pdf(input_path)
        if self._config.pages is not None:
            input_path = select_pdf_pages(
                input_path, self._config.pages, workspace / "selected"
            )
            validate_pdf(input_path)
        output_directory = workspace / "output"
        output_directory.mkdir()
        return FileContext(
            name=input_path.stem,
            input_file_path=input_path,
            output_path=output_directory,
        )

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


def _check_page(limit: int, offset: int) -> None:
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if offset < 0:
        raise ValueError("offset must not be negative")


def _with_source_pages(
    listener: RunEventListener | None, pages: Sequence[int] | None
) -> RunEventListener | None:
    """Report selected pages by their number in the source PDF.

    The steps only see a PDF of the selected pages, which they count from 1.
    """
    if listener is None or pages is None:
        return listener

    def report(event: RunEvent) -> None:
        """Pass an event on with the page number the host knows."""
        if event.page is not None:
            event = replace(event, page=_source_page(event.page, pages))
        listener(event)

    return report


def _source_page(page: int, pages: Sequence[int] | None) -> int:
    """Return the number in the source PDF of a page that the steps read."""
    return page if pages is None else sorted(set(pages))[page - 1]


def _edits_by_span(
    run: RenderedRun, edits: Sequence[TextEdit]
) -> dict[tuple[int, int], str]:
    """Key each edit by the page the steps read and its index there.

    Raises:
        ValueError: If an edit names a block that does not exist or whose source
            text differs, as after a rerun with ``no_cache`` that read it otherwise.
    """
    spans = {
        (page.page, index): span.translation
        for page in run.translation.data
        for index, span in enumerate(page.text)
    }
    found: dict[tuple[int, int], str] = {}
    for edit in edits:
        step_page = run.step_page(edit.page)
        if edit.index is None:
            continue
        key = (step_page or 0, edit.index)
        stored = spans.get(key)
        source_text = None if stored is None else stored.source_text
        if source_text is not None and run.has_marks:
            source_text = plain_text(source_text)
        if stored is None or source_text != edit.source_text:
            raise ValueError(
                f"An edit names a block that does not exist on page {edit.page}"
            )
        found[key] = (
            restore_marks(stored.translation, edit.translation)
            if run.has_marks
            else edit.translation
        )
    return found


def _step_pages(run: RenderedRun, pages: Sequence[int] | None) -> set[int] | None:
    """Return the steps' numbers of source pages, or None for every page.

    Raises:
        ValueError: If a page was not translated by the run.
    """
    if pages is None:
        return None
    if not pages:
        raise ValueError("pages must not be empty; use None for every page")
    found: set[int] = set()
    for page in pages:
        step_page = run.step_page(page)
        if step_page is None:
            raise ValueError(f"The run did not translate page {page}")
        found.add(step_page)
    return found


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
