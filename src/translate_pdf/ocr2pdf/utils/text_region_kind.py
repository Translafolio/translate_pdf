from ..model.constant import LAYOUT_CLASS_KINDS
from ..model.text_region_kind import TextRegionKind


def parse_text_region_kind(value: object) -> TextRegionKind | None:
    """Read an optional stored or model-provided region kind."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("OCR text region kind must be a string or null")
    try:
        return TextRegionKind(value)
    except ValueError:
        raise ValueError(f"Unknown OCR text region kind: {value}") from None


def serialize_text_region_kind(kind: TextRegionKind | None) -> dict[str, str]:
    """Return the JSON field for a classified region, or nothing when unset."""
    return {} if kind is None else {"kind": kind.value}


def layout_class_kind(value: object) -> TextRegionKind | None:
    """Return the role a layout engine gave a block, or None for an unknown one."""
    return LAYOUT_CLASS_KINDS.get(value) if isinstance(value, str) else None
