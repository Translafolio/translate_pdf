from enum import StrEnum


class TextRegionKind(StrEnum):
    """Visual role of an OCR text region on a page."""

    DIALOGUE = "dialogue"
    NARRATION = "narration"
    SOUND_EFFECT = "sound_effect"
    SIGN = "sign"
    LOGO = "logo"
    WATERMARK = "watermark"
    OTHER = "other"
