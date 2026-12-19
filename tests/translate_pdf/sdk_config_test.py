from typing import cast

import pytest

from translate_pdf.ocr2pdf.model.ocr_config import OCRConfig
from translate_pdf.ocr2pdf.model.ocr_provider_type import OcrProviderType
from translate_pdf.sdk.v1.model.sdk_config import SdkConfig
from translate_pdf.shared.language.model.language import Language
from translate_pdf.text2pdf.model.text2pdf_config import Text2PdfConfig
from translate_pdf.translate.model.translation_provider_config import (
    TranslationProviderConfig,
)
from translate_pdf.translate.model.translation_provider_type import (
    TranslationProviderType,
)


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("ocr_provider", object(), "ocr_provider"),
        ("ocr", object(), "ocr must"),
        ("text2pdf", object(), "text2pdf must"),
        ("translation_provider", object(), "translation_provider"),
        ("translation", object(), "translation must"),
        ("source_language", " ", "source_language"),
        ("target_language", "", "target_language"),
        ("no_cache", 1, "no_cache"),
        ("skip_translation", 1, "skip_translation"),
        ("guess_series", 1, "guess_series"),
        ("cache_scope", 1, "cache_scope must be a string"),
        ("cache_scope", "  ", "cache_scope must not be blank"),
        ("cache_scope", "x" * 256, "cache_scope must be at most"),
        ("series", 1, "series must be a string"),
        ("series", "  ", "series must not be blank"),
        ("series", "x" * 256, "series must be at most"),
        ("pages", [1, 2], "pages must be a tuple"),
        ("pages", (1, True), "pages must be a tuple"),
        ("pages", ("1",), "pages must be a tuple"),
        ("pages", (), "pages must not be empty"),
        ("pages", (0,), "pages must be between"),
    ],
)
def test_sdk_config_rejects_invalid_values(field: str, bad_value: object, message: str) -> None:
    values: dict[str, object] = {
        "ocr_provider": OcrProviderType.RAPIDOCR,
        "ocr": OCRConfig(),
        "text2pdf": Text2PdfConfig(),
        "translation_provider": TranslationProviderType.LITELLM,
        "translation": TranslationProviderConfig(),
        "source_language": None,
        "target_language": Language.ENGLISH,
        "no_cache": False,
        "skip_translation": False,
        "series": None,
        "pages": None,
    }
    values[field] = bad_value
    config_values = cast(dict[str, object], values)
    with pytest.raises((TypeError, ValueError), match=message):
        SdkConfig(**config_values)


def test_sdk_config_accepts_series_and_pages() -> None:
    config = SdkConfig(series="One Piece", pages=(6, 14))

    assert config.series == "One Piece"
    assert config.pages == (6, 14)


@pytest.mark.parametrize("cache_scope", [None, "user-1"])
def test_sdk_config_accepts_a_cache_scope(cache_scope: str | None) -> None:
    assert SdkConfig(cache_scope=cache_scope).cache_scope == cache_scope
