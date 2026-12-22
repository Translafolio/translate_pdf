"""Version 1 SDK processing settings."""

from dataclasses import dataclass, field

from translate_pdf.ocr2pdf.model.ocr_config import OCRConfig
from translate_pdf.ocr2pdf.model.ocr_provider_type import OcrProviderType
from translate_pdf.shared.config.model.constant import DEFAULT_TARGET_LANGUAGE
from translate_pdf.shared.database.model.constant import CACHE_SCOPE_MAX_LENGTH
from translate_pdf.shared.language.model.language import Language
from translate_pdf.shared.pdf.model.constant import MAX_PDF_PAGE_COUNT
from translate_pdf.shared.series.model.constant import SERIES_TITLE_MAX_LENGTH
from translate_pdf.text2pdf.model.text2pdf_config import Text2PdfConfig
from translate_pdf.translate.model.translation_provider_config import (
    TranslationProviderConfig,
)
from translate_pdf.translate.model.translation_provider_type import (
    TranslationProviderType,
)


@dataclass(frozen=True)
class SdkConfig:
    """Typed processing settings supplied by the consuming application.

    Attributes:
        ocr_provider: Engine used to extract text and page layout.
        ocr: OCR language, quality, concurrency, and model settings.
        text2pdf: Rendering and optional visual model settings.
        translation_provider: Translation backend selection.
        translation: Translation model, endpoint, limits, and credential.
        source_language: Optional source language; defaults to the OCR language.
        target_language: Destination language.
        no_cache: Whether reusable OCR, translation, and PDF entries are bypassed.
        skip_translation: Whether to place the OCR text back untranslated, which
            is useful for checking text placement without a translation model.
        series: Optional series title, such as ``One Piece``. It selects the
            glossary and is registered when unknown, for everyone who uses the
            database, whatever their ``cache_scope``. When omitted, the series
            is guessed from the PDF title or file name, and a weak guess uses
            no glossary.
        pages: Optional 1-based page numbers to translate, such as
            ``(6, 14, 16)``. The result holds only those pages, in page order.
            None translates every page.
        guess_series: Whether to guess the series when ``series`` is omitted.
            Turn it off when several users share the database: otherwise one
            user's series and glossary can be applied to another's document.
        cache_scope: Optional name of the owner of the cached results, such as a
            user ID. Cached pages, translations, layouts and PDFs are only reused
            by runs with the same scope. None is a scope of its own, but a client
            without a scope can load the stored PDFs of every scope by their key.
    """

    ocr_provider: OcrProviderType = OcrProviderType.RAPIDOCR
    ocr: OCRConfig = field(default_factory=OCRConfig)
    text2pdf: Text2PdfConfig = field(default_factory=Text2PdfConfig)
    translation_provider: TranslationProviderType = TranslationProviderType.LITELLM
    translation: TranslationProviderConfig = field(
        default_factory=TranslationProviderConfig
    )
    source_language: Language | None = None
    target_language: Language = DEFAULT_TARGET_LANGUAGE
    no_cache: bool = False
    skip_translation: bool = False
    series: str | None = None
    pages: tuple[int, ...] | None = None
    guess_series: bool = True
    cache_scope: str | None = None

    def __post_init__(self) -> None:
        """Validate settings and reject values with incompatible types."""
        if not isinstance(self.ocr_provider, OcrProviderType):
            raise TypeError("ocr_provider must be an OcrProviderType")
        if not isinstance(self.ocr, OCRConfig):
            raise TypeError("ocr must be an OCRConfig")
        if not isinstance(self.text2pdf, Text2PdfConfig):
            raise TypeError("text2pdf must be a Text2PdfConfig")
        if not isinstance(self.translation_provider, TranslationProviderType):
            raise TypeError("translation_provider must be a TranslationProviderType")
        if not isinstance(self.translation, TranslationProviderConfig):
            raise TypeError("translation must be a TranslationProviderConfig")
        if self.source_language is not None and not isinstance(
            self.source_language, Language
        ):
            raise TypeError("source_language must be a Language or None")
        if not isinstance(self.target_language, Language):
            raise TypeError("target_language must be a Language")
        if not isinstance(self.no_cache, bool):
            raise TypeError("no_cache must be a boolean")
        if not isinstance(self.skip_translation, bool):
            raise TypeError("skip_translation must be a boolean")
        if not isinstance(self.guess_series, bool):
            raise TypeError("guess_series must be a boolean")
        if self.cache_scope is not None:
            if not isinstance(self.cache_scope, str):
                raise TypeError("cache_scope must be a string or None")
            if not self.cache_scope.strip():
                raise ValueError("cache_scope must not be blank")
            if len(self.cache_scope) > CACHE_SCOPE_MAX_LENGTH:
                raise ValueError(
                    f"cache_scope must be at most {CACHE_SCOPE_MAX_LENGTH} characters"
                )
        if self.series is not None:
            if not isinstance(self.series, str):
                raise TypeError("series must be a string or None")
            if not self.series.strip():
                raise ValueError("series must not be blank")
            if len(self.series.strip()) > SERIES_TITLE_MAX_LENGTH:
                raise ValueError(
                    f"series must be at most {SERIES_TITLE_MAX_LENGTH} characters"
                )
        if self.pages is not None:
            if not isinstance(self.pages, tuple) or any(
                isinstance(page, bool) or not isinstance(page, int) for page in self.pages
            ):
                raise TypeError("pages must be a tuple of integers or None")
            if not self.pages:
                raise ValueError("pages must not be empty; use None for every page")
            if any(not 1 <= page <= MAX_PDF_PAGE_COUNT for page in self.pages):
                raise ValueError(
                    f"pages must be between 1 and {MAX_PDF_PAGE_COUNT}"
                )
