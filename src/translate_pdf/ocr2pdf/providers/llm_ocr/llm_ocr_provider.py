import logging
from collections.abc import Generator, Sequence
from pathlib import Path

import pymupdf
from litellm import ModelResponse

from ....shared.image.utils.llm_image import (
    llm_image_part,
    render_llm_page_image,
)
from ....shared.litellm.utils.completion import complete
from ...model.constant import (
    LLM_OCR_BAND_USER_PROMPT,
    LLM_OCR_GLOSSARY_MAX_TERMS,
    LLM_OCR_GLOSSARY_PROMPT,
    LLM_OCR_MAX_RESPONSE_ATTEMPTS,
    LLM_OCR_SYSTEM_PROMPT,
    LLM_OCR_USER_PROMPT,
)
from ...model.llm_ocr_config import LlmOcrConfig
from ...model.llm_ocr_response_error import LlmOcrResponseError
from ...model.metadata import BoundingBox, TextMetadata
from ...model.ocr_config import OCRConfig
from ...model.ocr_result import OcrResult
from ...utils.detected_boxes import snap_to_detected_lines
from ...utils.llm_ocr_response import (
    build_llm_ocr_response_format,
    parse_llm_ocr_response,
)
from ...utils.page_bands import merge_band_spans, page_bands
from ...utils.pdf_runtime import pdf_runtime
from ..ocr_provider import OcrProvider
from ..rapidocr.rapidocr_provider import RapidOCRProvider

logger = logging.getLogger(__name__)


class LlmOcrProvider(OcrProvider):
    """Read pages serially, with fresh messages and one image per request.

    ``glossary_terms`` are series names offered to the model as spelling hints.
    """

    def __init__(
        self,
        config: LlmOcrConfig,
        glossary_terms: Sequence[str] = (),
    ) -> None:
        self._config = config
        terms = tuple(dict.fromkeys(term.strip() for term in glossary_terms if term.strip()))
        self._glossary_terms = terms[:LLM_OCR_GLOSSARY_MAX_TERMS]
        self._glossary_hint = (
            LLM_OCR_GLOSSARY_PROMPT.format(
                terms=", ".join(terms[:LLM_OCR_GLOSSARY_MAX_TERMS])
            )
            if terms
            else ""
        )

    @property
    def name(self) -> str:
        return "llm_ocr"

    def get_page_count(self, input_path: Path) -> int:
        with pymupdf.open(input_path) as document:
            return document.page_count

    def extract_pages(
        self,
        input_path: Path,
        ocr_config: OCRConfig,
        page_numbers: Sequence[int] | None = None,
    ) -> Generator[OcrResult]:
        with pymupdf.open(input_path) as document:
            page_indices = (
                range(document.page_count)
                if page_numbers is None
                else (page_number - 1 for page_number in page_numbers)
            )
            for page_index in page_indices:
                if not 0 <= page_index < document.page_count:
                    raise ValueError("Requested OCR page is outside the PDF")
                page_number = page_index + 1
                logger.info(
                    "LLM OCR started page: %s provider: %s model: %s "
                    "context_scope: page context_window_tokens: %s "
                    "max_output_tokens: %s",
                    page_number,
                    self.name,
                    self._config.model,
                    self._config.context_window_tokens,
                    self._config.max_output_tokens,
                )
                yield self._extract_page(
                    document.load_page(page_index), page_number, ocr_config
                )

    def extract_pages_for_numbers(
        self,
        input_path: Path,
        ocr_config: OCRConfig,
        page_numbers: Sequence[int],
    ) -> Generator[OcrResult]:
        yield from self.extract_pages(input_path, ocr_config, page_numbers)

    def _extract_page(
        self,
        page: pymupdf.Page,
        page_number: int,
        ocr_config: OCRConfig,
    ) -> OcrResult:
        with pdf_runtime():
            rect = page.rect
        page_bounds = BoundingBox(
            x=float(rect.x0),
            y=float(rect.y0),
            width=float(rect.width),
            height=float(rect.height),
        )
        bands = page_bands(page_bounds)
        try:
            band_spans = [
                self._read_image(
                    self._render_page_image(page, ocr_config, band, self._config.model),
                    ocr_config.ocr_language.ocr_code,
                    band,
                    page_number,
                    band_position=(index, len(bands)),
                )
                for index, band in enumerate(bands, start=1)
            ]
        except LlmOcrResponseError as error:
            if not error.fallbackable:
                raise
            logger.warning(
                "LLM OCR response fallback page: %s model: %s provider: rapidocr "
                "reason: %s",
                page_number,
                self._config.model,
                error,
            )
            try:
                fallback = RapidOCRProvider().extract_page(page, ocr_config)
            except (
                AssertionError,
                ImportError,
                IndexError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                pymupdf.mupdf.FzErrorBase,
            ) as fallback_error:
                raise LlmOcrResponseError(
                    "LLM OCR response was invalid and RapidOCR fallback failed "
                    f"error_type: {type(fallback_error).__name__}",
                    retryable=False,
                ) from error
            if not fallback.metadata:
                raise LlmOcrResponseError(
                    "LLM OCR response was invalid and RapidOCR fallback returned no text",
                    retryable=False,
                ) from error
            logger.info(
                "OCR fallback completed page: %s provider: rapidocr spans: %s",
                page_number,
                len(fallback.metadata),
            )
            return OcrResult(
                page_number=page_number,
                text=fallback.text,
                metadata=fallback.metadata,
                ocr_attempted=fallback.ocr_attempted,
                native_fallback=fallback.native_fallback,
            )
        metadata = self._measure_boxes(
            page,
            page_number,
            ocr_config,
            merge_band_spans(page_bounds, bands, band_spans),
        )
        return OcrResult(
            page_number=page_number,
            text=_build_page_text(metadata),
            metadata=metadata,
            ocr_attempted=True,
        )

    @staticmethod
    def _measure_boxes(
        page: pymupdf.Page,
        page_number: int,
        ocr_config: OCRConfig,
        metadata: list[TextMetadata],
    ) -> list[TextMetadata]:
        """Keep the model's text and take positions from a text detector."""
        if not metadata:
            return metadata
        try:
            with pdf_runtime():
                lines = RapidOCRProvider().detect_lines(page, ocr_config)
        except (
            AssertionError,
            ImportError,
            IndexError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            logger.warning(
                "LLM OCR box measurement failed page: %s error_type: %s; "
                "keeping the model boxes",
                page_number,
                type(error).__name__,
            )
            return metadata
        return snap_to_detected_lines(metadata, lines)

    @staticmethod
    def _render_page_image(
        page: pymupdf.Page,
        ocr_config: OCRConfig,
        area: BoundingBox,
        model: str | None = None,
    ) -> str:
        clip = pymupdf.Rect(area.x, area.y, area.x + area.width, area.y + area.height)
        with pdf_runtime():
            return render_llm_page_image(
                page,
                ocr_config.ocr_dpi.value,
                model=model,
                clip=None if clip == page.rect else clip,
            )

    def _read_image(
        self,
        image_url: str,
        language: str,
        page_bounds: BoundingBox,
        page_number: int,
        *,
        band_position: tuple[int, int] = (1, 1),
    ) -> list[TextMetadata]:
        correction = ""
        for attempt in range(1, LLM_OCR_MAX_RESPONSE_ATTEMPTS + 1):
            response = self._request_image(
                image_url, language, page_bounds, correction, band_position
            )
            try:
                return _parse_image_response(response, page_bounds)
            except LlmOcrResponseError as error:
                if not error.retryable or attempt == LLM_OCR_MAX_RESPONSE_ATTEMPTS:
                    raise LlmOcrResponseError(
                        f"LLM OCR failed page: {page_number} model: {self._config.model} "
                        f"attempt: {attempt}/{LLM_OCR_MAX_RESPONSE_ATTEMPTS} "
                        f"reason: {error}",
                        retryable=False,
                        fallbackable=error.retryable,
                    ) from error
                correction = f"\nCorrect this validation issue: {error}"
                logger.warning(
                    "LLM OCR response rejected page: %s model: %s attempt: %s/%s "
                    "reason: %s; retrying with the OCR schema",
                    page_number,
                    self._config.model,
                    attempt,
                    LLM_OCR_MAX_RESPONSE_ATTEMPTS,
                    error,
                )
        raise RuntimeError("LLM OCR response attempts exhausted")

    def _request_image(
        self,
        image_url: str,
        language: str,
        page_bounds: BoundingBox,
        correction: str,
        band_position: tuple[int, int] = (1, 1),
    ) -> ModelResponse:
        # Construct every request from this page only, including retries.
        # Keep previous page images and responses out of the model's messages.
        response_format = build_llm_ocr_response_format()
        band, band_count = band_position
        prompt = LLM_OCR_USER_PROMPT if band_count == 1 else LLM_OCR_BAND_USER_PROMPT
        request_prompt = prompt.format(
            language=language,
            band=band,
            band_count=band_count,
            page_width=page_bounds.width,
            page_height=page_bounds.height,
        )
        return complete(
            self._config,
            [
                {"role": "system", "content": LLM_OCR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": request_prompt + self._glossary_hint + correction,
                        },
                        llm_image_part(image_url, self._config.model),
                    ],
                },
            ],
            response_format=response_format,
            disable_thinking=True,
        )


def _parse_image_response(
    response: ModelResponse,
    page_bounds: BoundingBox,
) -> list[TextMetadata]:
    if not response.choices:
        raise LlmOcrResponseError("model returned no choices")
    choice = response.choices[0]
    if choice.finish_reason in {"length", "max_tokens"}:
        raise LlmOcrResponseError(
            "response reached the output token limit; increase "
            "ocr.llm_ocr.max_output_tokens",
            retryable=False,
        )
    if choice.finish_reason == "content_filter":
        raise LlmOcrResponseError("model filtered the response", retryable=False)
    content = choice.message.content
    if not isinstance(content, str) or not content.strip():
        raise LlmOcrResponseError("model returned no final answer")
    try:
        return parse_llm_ocr_response(content, page_bounds)
    except (TypeError, ValueError) as error:
        raise LlmOcrResponseError(str(error)) from error


def _build_page_text(metadata: list[TextMetadata]) -> str:
    return "\n".join(span.text for span in metadata) + ("\n" if metadata else "")
