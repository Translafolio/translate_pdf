from pathlib import Path

import pytest

from translate_pdf.ocr2pdf.model.ocr_engine_unavailable_error import (
    OcrEngineUnavailableError,
)
from translate_pdf.ocr2pdf.utils import tesseract
from translate_pdf.shared.language.model.language import Language


def test_installed_language_data_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "jpn.traineddata").touch()
    monkeypatch.setattr(tesseract.pymupdf, "get_tessdata", lambda: str(tmp_path))

    tesseract.require_tesseract_language(Language.JAPANESE)

    with pytest.raises(OcrEngineUnavailableError, match="language data is unavailable"):
        tesseract.require_tesseract_language(Language.ENGLISH)


def test_a_host_without_tesseract_is_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_installation() -> str:
        raise RuntimeError("No tessdata specified and Tesseract is not installed")

    monkeypatch.setattr(tesseract.pymupdf, "get_tessdata", no_installation)

    with pytest.raises(OcrEngineUnavailableError, match="language data is unavailable"):
        tesseract.require_tesseract_language(Language.JAPANESE)
