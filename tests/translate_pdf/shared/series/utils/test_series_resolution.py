from pathlib import Path

import pymupdf
import pytest

from translate_pdf.shared.series.model.series import Series
from translate_pdf.shared.series.model.series_match import SeriesMatch
from translate_pdf.shared.series.model.series_match_source import SeriesMatchSource
from translate_pdf.shared.series.utils import series_resolution as resolution

ONE_PIECE = Series(1, "One Piece", ("ワンピース",))


def _pdf(path: Path, title: str = "") -> Path:
    document = pymupdf.open()
    document.new_page()
    document.set_metadata({"title": title})
    document.save(path)
    document.close()
    return path


def _patch_catalog(
    monkeypatch: pytest.MonkeyPatch,
    catalog: list[Series],
    stored: SeriesMatch | None = None,
) -> None:
    monkeypatch.setattr(resolution, "list_series", lambda: catalog)
    monkeypatch.setattr(resolution, "get_reusable_document_series", lambda sha: stored)


def test_explicit_title_finds_or_registers_the_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _pdf(tmp_path / "chapter.pdf")
    _patch_catalog(monkeypatch, [ONE_PIECE])
    saved: list[str] = []

    def save(title: str) -> Series:
        saved.append(title)
        return Series(2, title)

    monkeypatch.setattr(resolution, "save_series", save)

    found = resolution.resolve_document_series(source, "ワンピース")
    assert found == SeriesMatch(ONE_PIECE, SeriesMatchSource.EXPLICIT, 1.0)
    assert saved == []

    created = resolution.resolve_document_series(source, "Kaiju No. 8")
    assert created == SeriesMatch(Series(2, "Kaiju No. 8"), SeriesMatchSource.EXPLICIT, 1.0)
    assert saved == ["Kaiju No. 8"]


def test_stored_assignment_is_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = SeriesMatch(ONE_PIECE, SeriesMatchSource.DOCUMENT, 1.0)
    _patch_catalog(monkeypatch, [], stored)

    assert resolution.resolve_document_series(_pdf(tmp_path / "x.pdf")) == stored


def test_metadata_title_then_file_name_are_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_catalog(monkeypatch, [ONE_PIECE])

    by_metadata = resolution.resolve_document_series(
        _pdf(tmp_path / "scan.pdf", "One Piece Vol. 3")
    )
    assert by_metadata is not None
    assert by_metadata.source is SeriesMatchSource.METADATA

    by_name = resolution.resolve_document_series(_pdf(tmp_path / "ONE_PIECE_01.pdf"))
    assert by_name == SeriesMatch(ONE_PIECE, SeriesMatchSource.FILENAME, 1.0)

    unknown = resolution.resolve_document_series(_pdf(tmp_path / "SHONEN_MANGA.pdf", "Weekly"))
    assert unknown is None


def test_no_catalog_means_no_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_catalog(monkeypatch, [])

    assert resolution.resolve_document_series(_pdf(tmp_path / "ONE_PIECE.pdf")) is None


def test_match_series_from_page_text(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_catalog(monkeypatch, [ONE_PIECE])

    assert resolution.match_series_from_page_text(["ONE PIECE"]) == SeriesMatch(
        ONE_PIECE, SeriesMatchSource.PAGE, 1.0
    )
    assert resolution.match_series_from_page_text(["JUMP"]) is None
    assert resolution.match_series_from_page_text(["!"]) is None

    _patch_catalog(monkeypatch, [])
    assert resolution.match_series_from_page_text(["ONE PIECE"]) is None
