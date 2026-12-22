"""Load what a stored final PDF was rendered from."""

from collections.abc import Mapping

from ...ocr2pdf.model.constant import OCR2PDF_FEATURE_NAME
from ...ocr2pdf.utils.metadata import deserialize_ocr_metadata
from ...shared.database.utils.run_repository import (
    get_processing_run_app_config,
    get_processing_run_step_pages,
    get_processing_run_step_result,
)
from ...shared.database.utils.text2pdf_repository import get_cached_pdf_origin
from ...shared.document.model.document_type import DocumentType
from ...translate.model.constant import TRANSLATION_FEATURE_NAME
from ...translate.model.metadata import TranslationMetadata
from ...translate.utils.metadata import deserialize_translation_metadata
from ..model.rendered_run import RenderedRun
from ..model.run_page_selection import RunPageSelection
from .text_edits import remove_marks


def load_rendered_run(cache_key: str) -> RenderedRun | None:
    """Return the OCR and translation of the run behind a stored PDF.

    Returns None when no PDF is stored under the key. A rerun with ``no_cache``
    stores its PDF under the same key, and from then on that run is returned.
    """
    origin = get_cached_pdf_origin(cache_key)
    if origin is None:
        return None
    run_id = origin.run_id
    document = _document_settings(run_id)
    return RenderedRun(
        run_id=run_id,
        source_sha256=origin.source_sha256,
        has_marks=_has_marks(document),
        pages=_page_selection(document),
        ocr=deserialize_ocr_metadata(
            get_processing_run_step_result(run_id, OCR2PDF_FEATURE_NAME), run_id
        ),
        translation=deserialize_translation_metadata(
            get_processing_run_step_result(run_id, TRANSLATION_FEATURE_NAME)
        ),
    )


def load_rendered_translation(
    cache_key: str, source_page: int | None = None
) -> tuple[RunPageSelection, TranslationMetadata] | None:
    """Return the translation behind a stored PDF as plain text, without its OCR.

    With ``source_page``, the translation holds only that page, which is empty when
    the run did not translate it. Returns None when no PDF is stored under the key.
    """
    origin = get_cached_pdf_origin(cache_key)
    if origin is None:
        return None
    run_id = origin.run_id
    document = _document_settings(run_id)
    pages = _page_selection(document)
    if source_page is None:
        result = get_processing_run_step_result(run_id, TRANSLATION_FEATURE_NAME)
    else:
        step_page = pages.step_page(source_page)
        result = get_processing_run_step_pages(
            run_id, TRANSLATION_FEATURE_NAME, [] if step_page is None else [step_page]
        )
    translation = deserialize_translation_metadata(result)
    return pages, remove_marks(translation) if _has_marks(document) else translation


def _document_settings(run_id: int) -> Mapping[str, object]:
    document = get_processing_run_app_config(run_id).get("document")
    if not isinstance(document, dict):
        raise TypeError("Stored run settings have no document")
    return document


def _has_marks(document: Mapping[str, object]) -> bool:
    return document.get("type") == DocumentType.DOCUMENT.value


def _page_selection(document: Mapping[str, object]) -> RunPageSelection:
    """Read the pages the run translated from its stored settings."""
    pages = document.get("pages")
    if pages is None:
        return RunPageSelection(None)
    if not isinstance(pages, list) or not all(
        isinstance(page, int) and not isinstance(page, bool) for page in pages
    ):
        raise TypeError("Stored run settings have an invalid page selection")
    return RunPageSelection(tuple(sorted(set(pages))))
