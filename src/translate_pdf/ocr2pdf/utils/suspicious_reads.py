"""Language-independent checks that flag OCR readings worth reading again.

The checks need no dictionary: they look at which scripts the letters belong
to, at characters OCR emits only when it fails, and at how much of a speech
region the reading fills. Sound effects, logos and watermarks are skipped:
their lettering is decorative and often legitimately sparse or mixed-script.
Script and fill checks apply only to dialogue and narration, because signs
and other text often carry English words, URLs or credits on purpose.
"""

import unicodedata
from collections.abc import Sequence

from ..model.constant import (
    DEFAULT_EXPECTED_SCRIPTS,
    EXPECTED_SCRIPTS_BY_OCR_CODE,
    SUSPICIOUS_EXPECTED_SCRIPT_MINIMUM_SHARE,
    SUSPICIOUS_MINIMUM_FILL_CAPACITY,
    SUSPICIOUS_MINIMUM_FILL_RATIO,
    SUSPICIOUS_MINIMUM_LETTERS,
)
from ..model.metadata import TextMetadata
from ..model.suspicious_read_reason import SuspiciousReadReason
from ..model.text_region_kind import TextRegionKind

_SKIPPED_KINDS = frozenset(
    {TextRegionKind.SOUND_EFFECT, TextRegionKind.LOGO, TextRegionKind.WATERMARK}
)
_SPEECH_KINDS = frozenset({TextRegionKind.DIALOGUE, TextRegionKind.NARRATION})


def find_read_issue(span: TextMetadata, ocr_code: str) -> SuspiciousReadReason | None:
    """Return why ``span`` looks misread, or None when it looks plausible."""
    if span.kind in _SKIPPED_KINDS:
        return None
    text = unicodedata.normalize("NFKC", span.text)
    if not text.strip():
        return SuspiciousReadReason.EMPTY
    if any(_is_invalid(character) for character in text):
        return SuspiciousReadReason.INVALID_CHARACTERS
    if span.kind not in _SPEECH_KINDS:
        return None
    if _expected_script_share(text, ocr_code) < SUSPICIOUS_EXPECTED_SCRIPT_MINIMUM_SHARE:
        return SuspiciousReadReason.UNEXPECTED_SCRIPT
    if _fill_ratio(span, text) < SUSPICIOUS_MINIMUM_FILL_RATIO:
        return SuspiciousReadReason.PARTIAL_READ
    return None


def contains_name(span: TextMetadata, names: Sequence[str]) -> bool:
    """Return whether a sound effect reads as one of ``names``.

    Name hints can lead a vision model to read stylized lettering as a name,
    so such readings are checked again without the hints.
    """
    if span.kind is not TextRegionKind.SOUND_EFFECT:
        return False
    text = "".join(unicodedata.normalize("NFKC", span.text).split())
    return any("".join(name.split()) in text for name in names if name.strip())


def is_expected_script_reading(text: str, ocr_code: str) -> bool:
    """Return whether ``text`` has letters, and they are mostly the language's.

    Unlike the speech check, short readings get no exemption: a sound effect
    re-read as "802N" has one letter, and it is not Japanese.
    """
    scripts = EXPECTED_SCRIPTS_BY_OCR_CODE.get(ocr_code, DEFAULT_EXPECTED_SCRIPTS)
    letters = [character for character in text if unicodedata.category(character).startswith("L")]
    if not letters:
        return False
    expected = sum(
        unicodedata.name(character, "").startswith(scripts) for character in letters
    )
    return expected / len(letters) >= SUSPICIOUS_EXPECTED_SCRIPT_MINIMUM_SHARE


def _is_invalid(character: str) -> bool:
    category = unicodedata.category(character)
    return character == "�" or category in {"Co", "Cs", "Cn"} or (
        category == "Cc" and not character.isspace()
    )


def _expected_script_share(text: str, ocr_code: str) -> float:
    """Return the share of letters in the language's scripts, 1 for few letters."""
    scripts = EXPECTED_SCRIPTS_BY_OCR_CODE.get(ocr_code, DEFAULT_EXPECTED_SCRIPTS)
    letters = [character for character in text if unicodedata.category(character).startswith("L")]
    if len(letters) < SUSPICIOUS_MINIMUM_LETTERS:
        return 1.0
    expected = sum(
        unicodedata.name(character, "").startswith(scripts) for character in letters
    )
    return expected / len(letters)


def _fill_ratio(span: TextMetadata, text: str) -> float:
    """Return the characters read divided by those the box holds, 1 if unknown."""
    try:
        font_size = float(span.font_size.removesuffix("px").removesuffix("pt"))
    except ValueError:
        return 1.0
    box = span.bounding_box
    if font_size <= 0 or box.width <= 0 or box.height <= 0:
        return 1.0
    capacity = (box.width * box.height) / (font_size * font_size)
    if capacity < SUSPICIOUS_MINIMUM_FILL_CAPACITY:
        return 1.0
    characters = sum(not character.isspace() for character in text)
    return characters / capacity
