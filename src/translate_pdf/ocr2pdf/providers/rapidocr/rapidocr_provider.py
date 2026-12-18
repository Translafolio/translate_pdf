from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from importlib import import_module
from typing import cast, override

import pymupdf

from ....shared.language.model.language import Language
from ...model.metadata import TextSpan
from ...model.ocr_config import OCRConfig
from ...model.ocr_result import OcrResult
from ...utils.metadata import extract_text_metadata
from ...utils.vertical_text import is_vertical_page, read_vertical_page
from ..pymupdf4llm.py_mu_pdf4llm_provider import PyMuPDF4LLMProvider
from .rapid_ocr_api import FullOCR, OCRInterface, PageImage, RapidOCRAPI


class RapidOCRProvider(PyMuPDF4LLMProvider):
    """Read pages with RapidOCR.

    PyMuPDF4LLM writes every detected line back onto the page as horizontal text
    as large as its box is tall. Vertical columns then overlap, which repeats
    their text and reads them left to right. Vertical pages are therefore built
    from the detections themselves.
    """

    def __init__(self) -> None:
        super().__init__()
        self._detections: list[TextSpan] = []

    @property
    def name(self) -> str:
        return "rapidocr"

    @property
    def _ocr_module_name(self) -> str:
        return "pymupdf4llm.ocr.rapidocr_api"

    @property
    def _requires_tesseract(self) -> bool:
        return False

    def detect_lines(
        self,
        page: pymupdf.Page,
        ocr_config: OCRConfig,
    ) -> list[TextSpan]:
        """Return the measured text lines of a page, without grouping them.

        OCR prints what it read over the page, so it runs on a copy: the page is
        still shown to a vision model afterwards.
        """
        self._detections = []
        with pymupdf.open() as scratch:
            scratch.insert_pdf(
                page.parent, from_page=page.number, to_page=page.number, links=False
            )
            self._run_configured_ocr(
                scratch[0],
                dpi=ocr_config.ocr_dpi.value,
                language=ocr_config.ocr_language,
                keep_ocr_text=False,
            )
        return self._detections

    @override
    def extract_page(
        self,
        page: pymupdf.Page,
        ocr_config: OCRConfig,
    ) -> OcrResult:
        self._detections = []
        # Read the page's own text before OCR adds its text layer.
        native = self._extract_text_spans(
            page, page.get_textpage(flags=pymupdf.TEXTFLAGS_TEXT)
        )
        result = super().extract_page(page, ocr_config)
        if not is_vertical_page(self._detections):
            return result
        # Keep native text that OCR did not read again.
        lines = self._detections + [
            span
            for span in native
            if not any(
                pymupdf.Rect(span["bbox"]).intersects(line["bbox"])
                for line in self._detections
            )
        ]
        blocks = read_vertical_page(lines)
        return replace(
            result,
            text="".join(f"{block['text']}\n" for block in blocks),
            metadata=extract_text_metadata(blocks),
            native_fallback=False,
        )

    @override
    def _run_configured_ocr(
        self,
        page: pymupdf.Page,
        *,
        dpi: int,
        language: Language,
        keep_ocr_text: bool,
    ) -> None:
        adapter = cast(RapidOCRAPI, import_module(self._ocr_module_name))
        interface = cast(
            OCRInterface, import_module("pymupdf4llm.ocr.exec_ocr_interface")
        )
        engine: FullOCR = adapter.full_ocr
        # Only this backend selects its recognition model by language.
        if adapter.rapidocr_backend == "rapidocr":
            engine = partial(adapter.full_ocr, language=language.ocr_code)
        interface.exec_ocr_full(
            page,
            partial(self._record_detections, engine, page.rect),
            dpi=dpi,
            language=language.ocr_code,
            keep_ocr_text=keep_ocr_text,
        )

    def _record_detections(
        self,
        engine: FullOCR,
        page_bounds: pymupdf.Rect,
        image: PageImage,
    ) -> list[tuple[Sequence[Sequence[float]], str, float]]:
        found = engine(image)
        height, width = image.shape[:2]
        to_page = pymupdf.Rect(0, 0, width, height).torect(page_bounds)
        for corners, text, _ in found:
            columns = [float(corner[0]) for corner in corners]
            rows = [float(corner[1]) for corner in corners]
            box = pymupdf.Rect(min(columns), min(rows), max(columns), max(rows))
            box *= to_page
            if text.strip():
                self._detections.append(
                    {
                        "text": text.strip(),
                        "font": "",
                        # A line's smaller side is close to its character size.
                        "size": min(box.width, box.height),
                        "bbox": (box.x0, box.y0, box.x1, box.y1),
                    }
                )
        return found
