import json
from math import isfinite
from typing import cast

from ..model.constant import LLM_OCR_NORMALIZED_PAGE_SIZE
from ..model.metadata import BoundingBox, TextMetadata
from ..model.text_region_kind import TextRegionKind
from .text_region_kind import parse_text_region_kind


def build_llm_ocr_response_format() -> dict[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ocr_page",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "spans": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string", "minLength": 1},
                                "kind": {
                                    "type": "string",
                                    "enum": [kind.value for kind in TextRegionKind],
                                },
                                "fontFamily": {"type": ["string", "null"]},
                                "fontSize": {"type": "number", "exclusiveMinimum": 0},
                                "boundingBox": {
                                    "type": "object",
                                    "properties": {
                                        key: {
                                            "type": "number",
                                            "minimum": 0,
                                            "maximum": LLM_OCR_NORMALIZED_PAGE_SIZE,
                                        }
                                        for key in ("x", "y", "width", "height")
                                    },
                                    "required": ["x", "y", "width", "height"],
                                    "additionalProperties": False,
                                },
                            },
                            "required": [
                                "text",
                                "kind",
                                "fontFamily",
                                "fontSize",
                                "boundingBox",
                            ],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["spans"],
                "additionalProperties": False,
            },
        },
    }


def build_llm_ocr_region_response_format() -> dict[str, object]:
    """Return the schema for re-reading one cropped text region."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ocr_region",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    }


def parse_llm_ocr_region_response(content: str) -> str:
    """Return the text of a region re-read; it may be empty."""
    response = _load_response_object(content)
    text = response.get("text")
    if not isinstance(text, str):
        raise TypeError("LLM OCR region response must contain text")
    return text.strip()


def parse_llm_ocr_response(
    content: str,
    page_bounds: BoundingBox,
) -> list[TextMetadata]:
    response = _load_response_object(content)
    raw_spans = response.get("spans")
    if not isinstance(raw_spans, list):
        raise TypeError("LLM OCR response must contain a spans array")
    return [
        _parse_text_metadata(_as_mapping(raw_span, "LLM OCR span"), page_bounds)
        for raw_span in raw_spans
    ]


def _load_response_object(content: str) -> dict[str, object]:
    normalized_content = content.strip().removeprefix("\ufeff").strip()
    if not normalized_content:
        raise ValueError("LLM OCR returned empty text")
    if normalized_content.startswith("```"):
        opening, separator, remainder = normalized_content.partition("\n")
        if (
            separator
            and opening.strip().casefold() in {"```", "```json"}
            and remainder.endswith("```")
        ):
            normalized_content = remainder[:-3].strip()
    try:
        payload: object = json.loads(normalized_content)
    except json.JSONDecodeError as error:
        raise ValueError("LLM OCR returned invalid JSON") from error
    return _as_mapping(payload, "LLM OCR response")


def _parse_text_metadata(
    span: dict[str, object],
    page_bounds: BoundingBox,
) -> TextMetadata:
    text = _as_nonempty_string(span.get("text"), "LLM OCR span text")
    kind = parse_text_region_kind(span.get("kind"))
    font_family = _as_optional_font_family(span.get("fontFamily"))
    font_size = _as_positive_number(span.get("fontSize"), "LLM OCR font size")
    normalized_box = _as_mapping(
        span.get("boundingBox"),
        "LLM OCR span bounding box",
    )
    x = _as_normalized_coordinate(normalized_box.get("x"), "x")
    y = _as_normalized_coordinate(normalized_box.get("y"), "y")
    width = _as_normalized_coordinate(normalized_box.get("width"), "width")
    height = _as_normalized_coordinate(normalized_box.get("height"), "height")
    if width == 0 or height == 0:
        raise ValueError("LLM OCR span bounding box must have positive dimensions")
    if x + width > LLM_OCR_NORMALIZED_PAGE_SIZE:
        raise ValueError("LLM OCR span bounding box exceeds page width")
    if y + height > LLM_OCR_NORMALIZED_PAGE_SIZE:
        raise ValueError("LLM OCR span bounding box exceeds page height")

    return TextMetadata(
        text=text,
        font_family=font_family,
        font_size=f"{font_size:g}px",
        bounding_box=BoundingBox(
            x=page_bounds.x + page_bounds.width * x / LLM_OCR_NORMALIZED_PAGE_SIZE,
            y=page_bounds.y + page_bounds.height * y / LLM_OCR_NORMALIZED_PAGE_SIZE,
            width=page_bounds.width * width / LLM_OCR_NORMALIZED_PAGE_SIZE,
            height=page_bounds.height * height / LLM_OCR_NORMALIZED_PAGE_SIZE,
        ),
        kind=kind,
    )


def _as_mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{label} must be an object with string keys")
    return cast(dict[str, object], value)


def _as_nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _as_optional_font_family(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("LLM OCR font family must be a string or null")
    return value.strip() or None


def _as_positive_number(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{label} must be a positive finite number")
    return float(value)


def _as_normalized_coordinate(value: object, label: str) -> float:
    coordinate = _as_positive_number_or_zero(value, label)
    if coordinate > LLM_OCR_NORMALIZED_PAGE_SIZE:
        raise ValueError(
            f"LLM OCR bounding box {label} must not exceed "
            f"{LLM_OCR_NORMALIZED_PAGE_SIZE:g}"
        )
    return coordinate


def _as_positive_number_or_zero(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"LLM OCR bounding box {label} must be a finite number")
    return float(value)
