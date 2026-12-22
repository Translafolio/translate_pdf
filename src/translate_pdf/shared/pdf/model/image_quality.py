from dataclasses import dataclass


@dataclass(frozen=True)
class ImageQuality:
    """The pixel density and JPEG quality that compressed pictures keep."""

    dpi: int
    jpeg_quality: int
