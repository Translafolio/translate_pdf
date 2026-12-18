import pytest

from translate_pdf.ocr2pdf.model.llm_ocr_config import LlmOcrConfig
from translate_pdf.ocr2pdf.model.ocr_config import OCRConfig
from translate_pdf.shared.document.model.document_type import DocumentType


def test_default_settings_are_valid() -> None:
    config = OCRConfig()

    assert config.document_type is DocumentType.MANGA
    assert isinstance(config.llm_ocr, LlmOcrConfig)


def test_a_document_type_is_accepted() -> None:
    assert OCRConfig(document_type=DocumentType.DOCUMENT).document_type is (
        DocumentType.DOCUMENT
    )


@pytest.mark.parametrize(
    ("field", "value", "error", "message"),
    [
        ("ocr_language", "ja", TypeError, "ocr_language must be a Language"),
        ("ocr_dpi", 300, TypeError, "ocr_dpi must be an OCRDpi"),
        ("llm_ocr", {}, TypeError, "llm_ocr must be an LlmOcrConfig"),
        ("document_type", "manga", TypeError, "document_type must be a DocumentType"),
        ("max_workers", True, TypeError, "max_workers must be an integer"),
        ("max_workers", 1.5, TypeError, "max_workers must be an integer"),
        ("max_workers", 0, ValueError, "max_workers must be at least 1"),
        ("minimum_extracted_text_length", -1, ValueError, "non-negative"),
        ("minimum_extracted_text_length", True, ValueError, "non-negative"),
        ("minimum_extracted_text_length", 1.5, ValueError, "non-negative"),
        ("minimum_drawing_count_for_ocr", -1, ValueError, "non-negative"),
        ("minimum_drawing_count_for_ocr", False, ValueError, "non-negative"),
        ("minimum_image_coverage_for_ocr", 1.5, ValueError, "between 0 and 1"),
        ("minimum_image_coverage_for_ocr", -0.1, ValueError, "between 0 and 1"),
        ("minimum_image_coverage_for_ocr", True, ValueError, "between 0 and 1"),
        ("minimum_image_coverage_for_ocr", "half", ValueError, "between 0 and 1"),
    ],
)
def test_invalid_settings_are_rejected(
    field: str, value: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        OCRConfig(**{field: value})


@pytest.mark.parametrize("coverage", [0, 0.5, 1])
def test_image_coverage_accepts_the_whole_range(coverage: float) -> None:
    assert OCRConfig(minimum_image_coverage_for_ocr=coverage)
