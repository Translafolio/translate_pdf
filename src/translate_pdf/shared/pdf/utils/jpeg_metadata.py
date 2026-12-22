"""Remove what a camera wrote about a photo, without encoding it again."""

import re
import struct

from ..model.constant import (
    JPEG_APPLICATION_DATA,
    JPEG_COLOR_DATA,
    JPEG_COMMENT,
    JPEG_END_OF_IMAGE,
    JPEG_STANDALONE_MARKERS,
)

# Markers inside the pixel data are escaped, restart or fill bytes.
_MARKER = re.compile(rb"\xff([^\x00\xd0-\xd7\xff])")


def strip_jpeg_metadata(content: bytes) -> bytes:
    """Return the same picture without its place, date, device, comments and previews.

    Only what decides the colors stays. Further pictures in the file are left out too.
    The orientation goes with the rest, so read it first.
    """
    kept = bytearray(b"\xff\xd8")
    position = 0
    while (marker := _MARKER.search(content, position)) is not None:
        code = marker[1][0]
        if code == JPEG_END_OF_IMAGE:
            break
        position = marker.end()
        if code in JPEG_STANDALONE_MARKERS:
            continue
        (length,) = struct.unpack_from(">H", content, position)
        data = content[position + 2 : position + length]
        position += length
        if _is_metadata(code, data):
            continue
        # Pixel data has no length. It goes on until the next marker.
        following = _MARKER.search(content, position)
        end = len(content) if following is None else following.start()
        kept += content[marker.start() : end]
        position = end
    return bytes(kept + b"\xff\xd9")


def _is_metadata(code: int, data: bytes) -> bool:
    if code in JPEG_APPLICATION_DATA:
        beginning = JPEG_COLOR_DATA.get(code)
        return beginning is None or not data.startswith(beginning)
    return code == JPEG_COMMENT
