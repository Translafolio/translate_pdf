"""Read the letters of symbol fonts, which report plain ones."""

import re
import unicodedata

from ..model.constant import MATH_LETTER_FONTS

# Unicode named some letters before it added the mathematical alphabets.
_OLD_NAMES = {"FRAKTUR": "BLACK-LETTER"}
_FONTS = tuple(
    (re.compile(pattern, re.IGNORECASE), style) for pattern, style in MATH_LETTER_FONTS
)


def read_math_letters(text: str, font: str) -> str:
    """Return text with the double-struck, script or Fraktur letters of its font."""
    style = next((name for pattern, name in _FONTS if pattern.search(font)), None)
    if style is None:
        return text
    return "".join(_styled_letter(character, style) for character in text)


def _styled_letter(character: str, style: str) -> str:
    if not ("A" <= character <= "Z"):
        return character
    for name in (_OLD_NAMES.get(style, style), f"MATHEMATICAL {style}"):
        try:
            return unicodedata.lookup(f"{name} CAPITAL {character}")
        except KeyError:
            continue
    return character
