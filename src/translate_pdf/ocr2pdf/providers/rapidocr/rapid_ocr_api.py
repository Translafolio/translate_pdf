"""Typed views of the untyped PyMuPDF4LLM modules that run RapidOCR."""

from collections.abc import Sequence
from typing import Protocol

import pymupdf


class PageImage(Protocol):
    @property
    def shape(self) -> tuple[int, ...]:
        """Height, width, and channels of the rendered page."""


class FullOCR(Protocol):
    def __call__(
        self, image: PageImage
    ) -> list[tuple[Sequence[Sequence[float]], str, float]]: ...


class LanguageFullOCR(Protocol):
    def __call__(
        self, image: PageImage, language: str | None = None
    ) -> list[tuple[Sequence[Sequence[float]], str, float]]: ...


class RapidOCRAPI(Protocol):
    rapidocr_backend: str
    full_ocr: LanguageFullOCR


class OCRInterface(Protocol):
    def exec_ocr_full(
        self,
        page: pymupdf.Page,
        full_ocr: FullOCR,
        *,
        dpi: int,
        language: str,
        keep_ocr_text: bool,
    ) -> None: ...
