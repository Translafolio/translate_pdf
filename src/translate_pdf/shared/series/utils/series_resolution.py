"""Decide which series a document belongs to, from the most trusted source."""

import logging
from collections.abc import Iterable
from pathlib import Path

import pymupdf

from ...database.utils.document_repository import sha256_file
from ...database.utils.series_repository import (
    get_reusable_document_series,
    list_series,
    save_series,
)
from ..model.series_match import SeriesMatch
from ..model.series_match_source import SeriesMatchSource
from .series_match import find_series_by_name, match_series
from .series_title import series_title_guesses

logger = logging.getLogger(__name__)


def resolve_document_series(
    source_pdf: Path,
    explicit_title: str | None = None,
) -> SeriesMatch | None:
    """Return the document's series, or None when no source is trustworthy.

    Sources in order of trust: the explicit title, which is registered when
    unknown; an explicit or page-read assignment made earlier for the same
    file; the PDF title metadata; the file name. Metadata and file names are
    hints and must match a known series closely.
    """
    if explicit_title is not None:
        series = find_series_by_name(explicit_title, list_series()) or save_series(
            explicit_title
        )
        return _log_match(SeriesMatch(series, SeriesMatchSource.EXPLICIT, 1.0))

    stored = get_reusable_document_series(sha256_file(source_pdf))
    if stored is not None:
        return _log_match(stored)

    catalog = list_series()
    if not catalog:
        return None
    for source, name in (
        (SeriesMatchSource.METADATA, _pdf_title(source_pdf)),
        (SeriesMatchSource.FILENAME, source_pdf.stem),
    ):
        if not name:
            continue
        found = match_series(series_title_guesses(name), catalog)
        if found is not None:
            series, score = found
            return _log_match(SeriesMatch(series, source, score))
    logger.info("Series not identified; translating without a glossary")
    return None


def match_series_from_page_text(logo_texts: Iterable[str]) -> SeriesMatch | None:
    """Return the series whose title a page's logo lettering shows, if any.

    Used after OCR when no other source identified the series.
    """
    guesses = tuple(
        guess for text in logo_texts for guess in series_title_guesses(text)
    )
    if not guesses:
        return None
    catalog = list_series()
    found = match_series(guesses, catalog) if catalog else None
    if found is None:
        return None
    series, score = found
    return _log_match(SeriesMatch(series, SeriesMatchSource.PAGE, score))


def _pdf_title(source_pdf: Path) -> str:
    with pymupdf.open(source_pdf) as document:
        metadata = document.metadata or {}
    title = metadata.get("title")
    return title.strip() if isinstance(title, str) else ""


def _log_match(match: SeriesMatch) -> SeriesMatch:
    logger.info(
        "Series identified title: %s source: %s score: %.3f",
        match.series.title,
        match.source.value,
        match.score,
    )
    return match
