"""Check the Tesseract installation of the host."""

from pathlib import Path

import pymupdf

from ...shared.language.model.language import Language
from ..model.ocr_engine_unavailable_error import OcrEngineUnavailableError


def require_tesseract_language(language: Language) -> None:
    """Raise OcrEngineUnavailableError when the language data is not installed."""
    try:
        tessdata = pymupdf.get_tessdata()
    except RuntimeError:
        # Raised when no Tesseract installation is found.
        tessdata = None
    if not tessdata or not (
        Path(tessdata) / f"{language.ocr_code}.traineddata"
    ).is_file():
        raise OcrEngineUnavailableError(
            "Configured Tesseract language data is unavailable"
        )
