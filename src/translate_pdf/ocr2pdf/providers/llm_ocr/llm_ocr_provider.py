import json
import logging
from collections.abc import Generator, Sequence
from dataclasses import replace
from pathlib import Path

import pymupdf
from litellm import ModelResponse
from litellm.exceptions import APIError, InternalServerError

from ....shared.document.model.document_type import DocumentType
from ....shared.image.utils.llm_image import (
    llm_image_part,
    render_llm_page_image,
)
from ....shared.litellm.model.llm_usage import LlmPurpose
from ....shared.litellm.utils.completion import complete
from ...model.constant import (
    LLM_OCR_BAND_USER_PROMPT,
    LLM_OCR_GLOSSARY_MAX_TERMS,
    LLM_OCR_GLOSSARY_PROMPT,
    LLM_OCR_MAX_RESPONSE_ATTEMPTS,
    LLM_OCR_REPEAT_CORRECTION,
    LLM_OCR_REPEAT_LIMIT,
    LLM_OCR_REREAD_DPI,
    LLM_OCR_REREAD_MARGIN_RATIO,
    LLM_OCR_REREAD_MAX_REGIONS,
    LLM_OCR_REREAD_PROMPT,
    LLM_OCR_SYSTEM_PROMPT,
    LLM_OCR_USER_PROMPT,
    UNREAD_TEXT_MINIMUM_AGREEMENT,
)
from ...model.llm_ocr_config import LlmOcrConfig
from ...model.llm_ocr_response_error import (
    LlmOcrResponseError,
    RepeatedOcrOutput,
    TruncatedOcrOutput,
)
from ...model.metadata import BoundingBox, TextMetadata, TextSpan
from ...model.ocr_config import OCRConfig
from ...model.ocr_result import OcrResult
from ...model.suspicious_read_reason import SuspiciousReadReason
from ...utils.detected_boxes import drop_misplaced_repeats, snap_to_detected_lines
from ...utils.document_page import has_own_text
from ...utils.llm_ocr_response import (
    build_llm_ocr_region_response_format,
    build_llm_ocr_response_format,
    parse_llm_ocr_region_response,
    parse_llm_ocr_response,
)
from ...utils.page_bands import merge_band_spans, page_bands
from ...utils.pdf_runtime import pdf_runtime
from ...utils.suspicious_reads import (
    contains_name,
    find_read_issue,
    is_expected_script_reading,
)
from ...utils.text_similarity import repeated_share
from ...utils.unread_text import find_unread_regions, insert_in_reading_order
from ..ocr_provider import OcrProvider
from ..pymupdf4llm.py_mu_pdf4llm_provider import PyMuPDF4LLMProvider
from ..rapidocr.rapidocr_provider import RapidOCRProvider

logger = logging.getLogger(__name__)


class LlmOcrProvider(OcrProvider):
    """Read pages serially, with fresh messages and one image per request.

    ``glossary_terms`` are series names offered to the model as spelling hints.
    Regions whose reading looks wrong are read again from a zoomed crop.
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
                terms=json.dumps(
                    terms[:LLM_OCR_GLOSSARY_MAX_TERMS],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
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
            if ocr_config.document_type is DocumentType.DOCUMENT and has_own_text(page):
                # The page states its text exactly, so no model has to read it.
                return PyMuPDF4LLMProvider().extract_page(page, ocr_config)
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
                self._read_band(page, ocr_config, band, page_number, (index, len(bands)))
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
        metadata = merge_band_spans(page_bounds, bands, band_spans)
        lines = self._measure_lines(page, page_number, ocr_config)
        if lines:
            metadata = snap_to_detected_lines(
                drop_misplaced_repeats(metadata, lines), lines
            )
        metadata = self._reread_suspicious_regions(
            page, page_number, ocr_config, metadata
        )
        if lines:
            metadata = self._read_missed_regions(
                page, page_number, ocr_config, metadata, lines
            )
        return OcrResult(
            page_number=page_number,
            text=_build_page_text(metadata),
            metadata=metadata,
            ocr_attempted=True,
        )

    @staticmethod
    def _measure_lines(
        page: pymupdf.Page, page_number: int, ocr_config: OCRConfig
    ) -> list[TextSpan]:
        """Return the lines a text detector finds, or none when it fails."""
        try:
            with pdf_runtime():
                return RapidOCRProvider().detect_lines(page, ocr_config)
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
            return []

    def _reread_suspicious_regions(
        self,
        page: pymupdf.Page,
        page_number: int,
        ocr_config: OCRConfig,
        metadata: list[TextMetadata],
    ) -> list[TextMetadata]:
        """Read flagged regions again from a zoomed crop; keep better readings."""
        ocr_code = ocr_config.ocr_language.ocr_code
        flagged = [
            (index, reason)
            for index, span in enumerate(metadata)
            if (reason := _read_issue(span, ocr_code, self._glossary_terms)) is not None
        ]
        if len(flagged) > LLM_OCR_REREAD_MAX_REGIONS:
            logger.warning(
                "LLM OCR re-read limited page: %s flagged_regions: %s re_read: %s",
                page_number,
                len(flagged),
                LLM_OCR_REREAD_MAX_REGIONS,
            )
        result = list(metadata)
        for index, reason in flagged[:LLM_OCR_REREAD_MAX_REGIONS]:
            span = metadata[index]
            try:
                text = self._read_region(
                    page,
                    span.bounding_box,
                    ocr_code,
                    # A name read into a sound effect is checked without the hints.
                    use_hints=reason is not SuspiciousReadReason.NAME_IN_SOUND_EFFECT,
                )
            except (
                APIError,
                LlmOcrResponseError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                pymupdf.mupdf.FzErrorBase,
            ) as error:
                logger.warning(
                    "LLM OCR re-read failed page: %s region: %s reason: %s error_type: %s",
                    page_number,
                    index,
                    reason.value,
                    type(error).__name__,
                )
                continue
            candidate = replace(span, text=text)
            accepted = _is_better_reading(span, candidate, reason, ocr_code)
            if accepted:
                result[index] = candidate
            logger.info(
                "LLM OCR region re-read page: %s region: %s reason: %s accepted: %s",
                page_number,
                index,
                reason.value,
                accepted,
            )
        return result

    def _read_missed_regions(
        self,
        page: pymupdf.Page,
        page_number: int,
        ocr_config: OCRConfig,
        metadata: list[TextMetadata],
        lines: list[TextSpan],
    ) -> list[TextMetadata]:
        """Add text that only the detector found, when the model reads it there too."""
        ocr_code = ocr_config.ocr_language.ocr_code
        missed = find_unread_regions(metadata, lines, ocr_code)
        result = metadata
        for region in missed[:LLM_OCR_REREAD_MAX_REGIONS]:
            try:
                text = self._read_region(page, region.bounding_box, ocr_code)
            except (
                APIError,
                LlmOcrResponseError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                pymupdf.mupdf.FzErrorBase,
            ) as error:
                logger.warning(
                    "LLM OCR missed text not read page: %s error_type: %s",
                    page_number,
                    type(error).__name__,
                )
                continue
            accepted = repeated_share(region.text, text) >= UNREAD_TEXT_MINIMUM_AGREEMENT
            if accepted:
                result = insert_in_reading_order(result, replace(region, text=text))
            logger.info(
                "LLM OCR missed text read page: %s accepted: %s", page_number, accepted
            )
        return result

    def _read_region(
        self,
        page: pymupdf.Page,
        box: BoundingBox,
        ocr_code: str,
        *,
        use_hints: bool = True,
    ) -> str:
        margin = max(box.width, box.height) * LLM_OCR_REREAD_MARGIN_RATIO
        with pdf_runtime():
            clip = pymupdf.Rect(
                box.x - margin,
                box.y - margin,
                box.x + box.width + margin,
                box.y + box.height + margin,
            ) & page.rect
            if clip.is_empty:
                raise ValueError("Re-read region lies outside the page")
            image_url = render_llm_page_image(
                page, LLM_OCR_REREAD_DPI, model=self._config.model, clip=clip
            )
        response = complete(
            self._config,
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": LLM_OCR_REREAD_PROMPT.format(language=ocr_code)
                            + (self._glossary_hint if use_hints else ""),
                        },
                        llm_image_part(image_url, self._config.model),
                    ],
                },
            ],
            response_format=build_llm_ocr_region_response_format(),
            disable_thinking=True,
            purpose=LlmPurpose.OCR,
        )
        content = _response_content(response)
        try:
            return parse_llm_ocr_region_response(content)
        except (TypeError, ValueError) as error:
            raise LlmOcrResponseError(str(error)) from error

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

    def _read_band(
        self,
        page: pymupdf.Page,
        config: OCRConfig,
        band: BoundingBox,
        page_number: int,
        position: tuple[int, int],
    ) -> list[TextMetadata]:
        image = self._render_page_image(page, config, band, self._config.model)
        language = config.ocr_language.ocr_code
        correction = ""

        def read_part(
            url: str, bounds: BoundingBox, part: tuple[int, int]
        ) -> list[TextMetadata]:
            response = self._request_image(
                url, language, bounds, correction, part
            )
            return _parse_image_response(response, bounds)

        try:
            return self._read_image(
                image, language, band, page_number, band_position=position
            )
        except TruncatedOcrOutput:
            logger.warning(
                "OCR output truncated page: %s band: %s; splitting once",
                page_number,
                position[0],
            )
        except RepeatedOcrOutput:
            logger.warning(
                "OCR repetition page: %s band: %s; retrying with correction",
                page_number,
                position[0],
            )
            try:
                correction = LLM_OCR_REPEAT_CORRECTION
                return read_part(image, band, position)
            except LlmOcrResponseError as error:
                if not error.retryable and not isinstance(
                    error, (RepeatedOcrOutput, TruncatedOcrOutput)
                ):
                    raise
                logger.warning(
                    "OCR correction failed page: %s band: %s; splitting once",
                    page_number,
                    position[0],
                )

        parts = page_bands(band, force=True)
        try:
            readings = [
                read_part(
                    self._render_page_image(page, config, part, self._config.model),
                    part,
                    (index, len(parts)),
                )
                for index, part in enumerate(parts, 1)
            ]
        except LlmOcrResponseError as error:
            if not (
                error.retryable
                or isinstance(error, TruncatedOcrOutput)
                or (not correction and isinstance(error, RepeatedOcrOutput))
            ):
                raise
            raise LlmOcrResponseError(
                "OCR response invalid after splitting",
                retryable=False,
                fallbackable=True,
            ) from error
        return merge_band_spans(band, parts, readings)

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
            except TruncatedOcrOutput:
                raise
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
        previous = ""
        run_length = 0

        def check_repetition(text: str) -> None:
            nonlocal previous, run_length
            for character in text:
                run_length = run_length + 1 if character == previous else 1
                previous = character
                if run_length >= LLM_OCR_REPEAT_LIMIT and not character.isspace():
                    raise RepeatedOcrOutput()

        streaming = self._config.model.startswith("deepseek/")
        try:
            response = complete(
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
                purpose=LlmPurpose.OCR,
                on_text=check_repetition if streaming else None,
            )
        except InternalServerError as error:
            # Ollama can abort a loop before returning any response text.
            if self._config.model.startswith(("ollama/", "ollama_chat/")) and (
                "token repeat limit reached" in str(error)
            ):
                raise RepeatedOcrOutput() from error
            raise
        if not streaming and response.choices:
            content = response.choices[0].message.content
            if isinstance(content, str):
                check_repetition(content)
        return response


def _read_issue(
    span: TextMetadata,
    ocr_code: str,
    names: Sequence[str],
) -> SuspiciousReadReason | None:
    if contains_name(span, names):
        return SuspiciousReadReason.NAME_IN_SOUND_EFFECT
    return find_read_issue(span, ocr_code)


def _is_better_reading(
    original: TextMetadata,
    candidate: TextMetadata,
    reason: SuspiciousReadReason,
    ocr_code: str,
) -> bool:
    """Accept a re-read that passes the checks, or reads more of a partial one.

    For a sound effect read as a name, the reading made without hints wins
    only when it is written in the language's own script; otherwise the
    original is kept.
    """
    if not candidate.text.strip():
        return False
    if reason is SuspiciousReadReason.NAME_IN_SOUND_EFFECT:
        return candidate.text.strip() != original.text.strip() and (
            is_expected_script_reading(candidate.text, ocr_code)
        )
    issue = find_read_issue(candidate, ocr_code)
    if issue is None:
        return True
    return (
        reason is SuspiciousReadReason.PARTIAL_READ
        and issue is SuspiciousReadReason.PARTIAL_READ
        and len(candidate.text.strip()) > len(original.text.strip())
    )


def _parse_image_response(
    response: ModelResponse,
    page_bounds: BoundingBox,
) -> list[TextMetadata]:
    content = _response_content(response)
    try:
        return parse_llm_ocr_response(content, page_bounds)
    except (TypeError, ValueError) as error:
        raise LlmOcrResponseError(str(error)) from error


def _response_content(response: ModelResponse) -> str:
    if not response.choices:
        raise LlmOcrResponseError("model returned no choices")
    choice = response.choices[0]
    if choice.finish_reason in {"length", "max_tokens"}:
        raise TruncatedOcrOutput(
            "response reached the output token limit; increase "
            "ocr.llm_ocr.max_output_tokens",
            retryable=False,
        )
    if choice.finish_reason == "content_filter":
        raise LlmOcrResponseError("model filtered the response", retryable=False)
    content = choice.message.content
    if not isinstance(content, str) or not content.strip():
        raise LlmOcrResponseError("model returned no final answer")
    return content


def _build_page_text(metadata: list[TextMetadata]) -> str:
    return "\n".join(span.text for span in metadata) + ("\n" if metadata else "")
