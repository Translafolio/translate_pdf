from collections.abc import Sequence
from dataclasses import dataclass
from math import sqrt
from statistics import median
from typing import cast

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray

from ...ocr2pdf.model.metadata import BoundingBox
from ..model.constant import (
    INPAINT_DILATION,
    INPAINT_ENCLOSURE_AREA_RATIO,
    INPAINT_ENCLOSURE_MINIMUM_CHILDREN,
    INPAINT_ENCLOSURE_SPAN_FRACTION,
    INPAINT_FLAT_BACKGROUND_FRACTION,
    INPAINT_GRADIENT_KEPT_PERCENTILE,
    INPAINT_GRADIENT_MAXIMUM_FIT_ERROR,
    INPAINT_GRADIENT_MAXIMUM_GRAIN,
    INPAINT_GRADIENT_MINIMUM_GRAIN,
    INPAINT_GRADIENT_MINIMUM_RANGE,
    INPAINT_GRADIENT_PADDING,
    INPAINT_INK_TOLERANCE,
    INPAINT_MAX_PIXELS,
    INPAINT_MAXIMUM_INK_FRACTION,
    INPAINT_MAXIMUM_SLACK,
    INPAINT_MINIMUM_SLACK,
    INPAINT_PIXELS_PER_POINT,
    INPAINT_RADIUS,
    INPAINT_SLACK_RATIO,
    INPAINT_TEXTURE_DETAIL_RATIO,
    INPAINT_TEXTURE_MATCH_TOLERANCE,
    INPAINT_TEXTURE_SEARCH,
    INPAINT_TONE_DENSITY,
    INPAINT_TONE_DOT_SIZE,
)

type RgbImage = NDArray[np.uint8]


@dataclass(frozen=True)
class _RegionWindow:
    """Pixel areas around one erase box, relative to the page image."""

    window: pymupdf.IRect
    region: pymupdf.IRect
    reach: pymupdf.IRect
    dilation: int
    pixels_per_point: float


def is_scanned_page(page: pymupdf.Page) -> bool:
    return bool(page.get_images()) and not page.get_texttrace()


def inpaint_scanned_lettering(
    page: pymupdf.Page, regions: Sequence[BoundingBox]
) -> list[BoundingBox]:
    """Remove glyph ink from scanned erase boxes and return boxes left unhandled.

    Only connected ink that stays near an erase box is treated as lettering.
    Bubble borders, panel borders and artwork lines that leave the box are kept,
    and the surrounding screentone is reconstructed instead of covered.
    """
    if not regions:
        return []
    scale = min(
        INPAINT_PIXELS_PER_POINT, sqrt(INPAINT_MAX_PIXELS / page.rect.get_area())
    )
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale),
        colorspace=pymupdf.csRGB,
        alpha=False,
        annots=False,
    )
    image = (
        np.frombuffer(pixmap.samples_mv, dtype=np.uint8)
        .reshape(pixmap.height, pixmap.width, 3)
        .copy()
    )
    origin = pymupdf.Point(pixmap.x, pixmap.y)
    unhandled: list[BoundingBox] = []
    changed: list[pymupdf.IRect] = []
    for box in regions:
        areas = _region_window(box, scale, origin, image)
        if areas is None:
            continue
        handled, window = _erase_region(image, areas)
        if not handled:
            unhandled.append(box)
        elif window is not None:
            changed.append(window)
    for window in changed:
        _insert_patch(page, image, window, scale, origin)
    return unhandled


def _region_window(
    box: BoundingBox,
    scale: float,
    origin: pymupdf.Point,
    image: RgbImage,
) -> _RegionWindow | None:
    bounds = pymupdf.IRect(0, 0, image.shape[1], image.shape[0])
    slack_points = min(
        INPAINT_MAXIMUM_SLACK,
        max(INPAINT_MINIMUM_SLACK, INPAINT_SLACK_RATIO * min(box.width, box.height)),
    )
    slack = round(slack_points * scale)
    rect = pymupdf.Rect(
        box.x * scale - origin.x,
        box.y * scale - origin.y,
        (box.x + box.width) * scale - origin.x,
        (box.y + box.height) * scale - origin.y,
    )
    region = rect.irect & bounds
    if region.is_empty:
        return None
    window = (region + (-2 * slack, -2 * slack, 2 * slack, 2 * slack)) & bounds
    reach = (region + (-slack, -slack, slack, slack)) & bounds
    offset = (window.x0, window.y0, window.x0, window.y0)
    dilation = max(1, round(INPAINT_DILATION * scale))
    return _RegionWindow(window, region - offset, reach - offset, dilation, scale)


def _erase_region(
    image: RgbImage, areas: _RegionWindow
) -> tuple[bool, pymupdf.IRect | None]:
    window, region, reach = areas.window, areas.region, areas.reach
    crop = image[window.y0 : window.y1, window.x0 : window.x1]
    if _fill_dotted_gradient(crop, areas):
        return True, window
    reach_pixels = crop[reach.y0 : reach.y1, reach.x0 : reach.x1].reshape(-1, 3)
    background = np.median(reach_pixels, axis=0).astype(np.int16)
    distance = np.abs(crop.astype(np.int16) - background).max(axis=2)
    ink = (distance > INPAINT_INK_TOLERANCE).astype(np.uint8)
    count, raw_labels, stats, centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=8, ltype=cv2.CV_32S
    )
    # CV_32S is int32; OpenCV's stubs allow floating-point labels too.
    labels = cast(NDArray[np.int32], raw_labels)
    if _is_screentone(labels, stats, areas):
        return (True, window) if _copy_texture(image, areas) else (False, None)
    region_ink = ink[region.y0 : region.y1, region.x0 : region.x1]
    if float(region_ink.mean()) > INPAINT_MAXIMUM_INK_FRACTION:
        return False, None
    lettering = _lettering_labels(count, stats, centroids, region, reach)
    if not lettering:
        return True, None
    mask = _lettering_mask(labels, lettering, ink, reach, areas.dilation)
    surrounding = (mask == 0) & _area_mask(crop.shape[:2], reach)
    flat = (
        float(np.mean(distance[surrounding] <= INPAINT_INK_TOLERANCE))
        >= INPAINT_FLAT_BACKGROUND_FRACTION
        if surrounding.any()
        else True
    )
    if flat:
        crop[mask > 0] = background.astype(np.uint8)
    else:
        crop[:] = cv2.inpaint(crop, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return True, window


def _fill_dotted_gradient(crop: RgbImage, areas: _RegionWindow) -> bool:
    """Refill the erase box of a dotted gradient with a fitted, grained surface.

    Return False, changing nothing, when the surroundings are not one gradient.
    """
    region, reach = areas.region, areas.reach
    height, width = crop.shape[:2]
    ring = _area_mask(crop.shape[:2], reach) & ~_area_mask(crop.shape[:2], region)
    if not ring.any():
        return False
    # A median wider than a glyph keeps the gradient and drops grain and ink.
    kernel = max(3, (max(region.width, region.height) // 2) | 1)
    local = cv2.medianBlur(crop, kernel)
    grain = float(
        np.median(
            np.abs(crop.astype(np.int16) - local.astype(np.int16)).max(axis=2)[ring]
        )
    )
    rows, columns = np.nonzero(ring)
    smooth = local[rows, columns].mean(axis=1)
    if (
        float(np.ptp(smooth)) < INPAINT_GRADIENT_MINIMUM_RANGE
        or not INPAINT_GRADIENT_MINIMUM_GRAIN <= grain < INPAINT_GRADIENT_MAXIMUM_GRAIN
    ):
        return False
    surroundings = _surface_terms(columns, rows, width, height)
    fitted, *_ = np.linalg.lstsq(surroundings, smooth, rcond=None)
    error = np.abs(surroundings @ fitted - smooth)
    if float(np.median(error)) > INPAINT_GRADIENT_MAXIMUM_FIT_ERROR:
        return False
    # Leave out surroundings off the gradient, such as artwork past the border.
    kept = error <= np.percentile(error, INPAINT_GRADIENT_KEPT_PERCENTILE)
    rows, columns, surroundings = rows[kept], columns[kept], surroundings[kept]
    pad = round(INPAINT_GRADIENT_PADDING * areas.pixels_per_point)
    box = (region + (-pad, -pad, pad, pad)) & pymupdf.IRect(0, 0, width, height)
    # Fit the real pixels: their mean is the tone, while a median of dots is not.
    all_rows, all_columns = np.mgrid[0:height, 0:width]
    every = _surface_terms(all_columns.ravel(), all_rows.ravel(), width, height)
    surface = np.empty(crop.shape, dtype=np.float64)
    for channel in range(crop.shape[2]):
        values = crop[rows, columns, channel].astype(np.float64)
        coefficients, *_ = np.linalg.lstsq(surroundings, values, rcond=None)
        surface[:, :, channel] = (every @ coefficients).reshape(height, width)
    texture = _side_grain(crop.astype(np.float64) - surface, box)
    crop[box.y0 : box.y1, box.x0 : box.x1] = np.clip(
        surface[box.y0 : box.y1, box.x0 : box.x1] + texture, 0, 255
    )
    return True


def _surface_terms(
    columns: NDArray[np.intp], rows: NDArray[np.intp], width: int, height: int
) -> NDArray[np.float64]:
    """Return quadratic surface terms for pixel positions scaled to the crop."""
    x = columns.astype(np.float64) / width
    y = rows.astype(np.float64) / height
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)


def _side_grain(grain: NDArray[np.float64], box: pymupdf.IRect) -> NDArray[np.float64]:
    """Return the dot grain beside the box, on the same rows so its tone matches.

    The side with the least strong ink is used; without room on either side
    the fill stays smooth.
    """
    width = grain.shape[1]
    sides = [
        grain[box.y0 : box.y1, x0 : x0 + box.width]
        for x0 in (box.x0 - box.width, box.x1)
        if 0 <= x0 and x0 + box.width <= width
    ]
    if not sides:
        return np.zeros((box.height, box.width, grain.shape[2]))
    return min(sides, key=lambda side: float(np.percentile(np.abs(side), 99)))


def _is_screentone(
    labels: NDArray[np.int32], stats: NDArray[np.int32], areas: _RegionWindow
) -> bool:
    # Bubble borders and artwork lines form large components. Screentone forms
    # many tiny dots around the lettering.
    ring = _area_mask(labels.shape, areas.reach) & ~_area_mask(
        labels.shape, areas.region
    )
    if not ring.any():
        return False
    dot_area = (INPAINT_TONE_DOT_SIZE * areas.pixels_per_point) ** 2
    dots = (stats[:, cv2.CC_STAT_AREA] <= dot_area) & (np.arange(len(stats)) > 0)
    return float(np.mean(dots[labels[ring]])) > INPAINT_TONE_DENSITY


def _copy_texture(image: RgbImage, areas: _RegionWindow) -> bool:
    """Replace the erase box with a nearby patch whose pattern lines up."""
    bounds = pymupdf.IRect(0, 0, image.shape[1], image.shape[0])
    offset = (areas.window.x0, areas.window.y0, areas.window.x0, areas.window.y0)
    pad = areas.dilation
    target = (areas.region + offset + (-pad, -pad, pad, pad)) & bounds
    band = max(2 * pad, 4)
    context = (target + (-band, -band, band, band)) & bounds
    if target.is_empty or context == target:
        return False
    local_target = target - (context.x0, context.y0, context.x0, context.y0)
    border = ~_area_mask((context.height, context.width), local_target)
    expected = _pixels(image, context)[border]
    best: tuple[float, int, int] | None = None
    for dx, dy in _texture_offsets(target, band):
        source = context + (dx, dy, dx, dy)
        if not bounds.contains(source):
            continue
        cost = float(np.abs(_pixels(image, source)[border] - expected).mean())
        if (best is None or cost < best[0]) and not _has_detail(
            image, target + (dx, dy, dx, dy), areas.pixels_per_point
        ):
            best = (cost, dx, dy)
    if best is None or best[0] > INPAINT_TEXTURE_MATCH_TOLERANCE:
        return False
    _, dx, dy = best
    patch = image[target.y0 + dy : target.y1 + dy, target.x0 + dx : target.x1 + dx]
    image[target.y0 : target.y1, target.x0 : target.x1] = patch.copy()
    return True


def _texture_offsets(target: pymupdf.IRect, band: int) -> list[tuple[int, int]]:
    steps = (
        (0, -(target.height + 2 * band)),
        (0, target.height + 2 * band),
        (-(target.width + 2 * band), 0),
        (target.width + 2 * band, 0),
    )
    search = range(-INPAINT_TEXTURE_SEARCH, INPAINT_TEXTURE_SEARCH + 1)
    return [(x + dx, y + dy) for x, y in steps for dx in search for dy in search]


def _has_detail(image: RgbImage, area: pymupdf.IRect, pixels_per_point: float) -> bool:
    # Reject sources holding lettering or artwork detail instead of plain tone.
    pixels = _pixels(image, area)
    background = np.median(pixels.reshape(-1, 3), axis=0)
    ink = (np.abs(pixels - background).max(axis=2) > INPAINT_INK_TOLERANCE).astype(
        np.uint8
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        ink, connectivity=8, ltype=cv2.CV_32S
    )
    detail_area = (
        INPAINT_TEXTURE_DETAIL_RATIO * (INPAINT_TONE_DOT_SIZE * pixels_per_point) ** 2
    )
    height, width = ink.shape
    for label in range(1, count):
        x, y, w, h, area_size = (int(value) for value in stats[label])
        inside = x > 0 and y > 0 and x + w < width and y + h < height
        if inside and area_size > detail_area:
            return True
    return False


def _pixels(image: RgbImage, area: pymupdf.IRect) -> NDArray[np.int16]:
    return image[area.y0 : area.y1, area.x0 : area.x1].astype(np.int16)


def _lettering_labels(
    count: int,
    stats: NDArray[np.int32],
    centroids: NDArray[np.float64],
    region: pymupdf.IRect,
    reach: pymupdf.IRect,
) -> list[int]:
    candidates: list[int] = []
    for label in range(1, count):
        x, y, width, height = (int(value) for value in stats[label][:4])
        component = pymupdf.IRect(x, y, x + width, y + height)
        # Ink which leaves the reach belongs to a border or the artwork.
        if component.intersects(region) and reach.contains(component):
            candidates.append(label)
    if not candidates:
        return []
    typical_area = median(
        int(stats[label][2]) * int(stats[label][3]) for label in candidates
    )
    return [
        label
        for label in candidates
        if not _is_enclosure(label, candidates, stats, centroids, region, typical_area)
    ]


def _is_enclosure(
    label: int,
    candidates: list[int],
    stats: NDArray[np.int32],
    centroids: NDArray[np.float64],
    region: pymupdf.IRect,
    typical_area: float,
) -> bool:
    x, y, width, height = (int(value) for value in stats[label][:4])
    if (
        width < INPAINT_ENCLOSURE_SPAN_FRACTION * region.width
        or height < INPAINT_ENCLOSURE_SPAN_FRACTION * region.height
        or width * height < INPAINT_ENCLOSURE_AREA_RATIO * typical_area
    ):
        return False
    frame = pymupdf.Rect(x, y, x + width, y + height)
    children = sum(
        1
        for other in candidates
        if other != label
        and frame.contains(
            pymupdf.Point(float(centroids[other][0]), float(centroids[other][1]))
        )
    )
    return children >= INPAINT_ENCLOSURE_MINIMUM_CHILDREN


def _lettering_mask(
    labels: NDArray[np.int32],
    lettering: list[int],
    ink: NDArray[np.uint8],
    reach: pymupdf.IRect,
    radius: int,
) -> NDArray[np.uint8]:
    glyphs = np.isin(labels, lettering).astype(np.uint8)
    # Fill glyph counters and outlined lettering, whose dark core may match
    # dark artwork behind a light outline.
    contours, _ = cv2.findContours(glyphs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(glyphs)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    mask = np.asarray(cv2.dilate(filled, kernel), dtype=np.uint8)
    # Never paint over ink that belongs to borders or artwork.
    mask[(ink > 0) & (glyphs == 0)] = 0
    mask[~_area_mask(mask.shape, reach)] = 0
    return mask


def _area_mask(shape: tuple[int, ...], area: pymupdf.IRect) -> NDArray[np.bool_]:
    inside = np.zeros(shape[:2], dtype=np.bool_)
    inside[area.y0 : area.y1, area.x0 : area.x1] = True
    return inside


def _insert_patch(
    page: pymupdf.Page,
    image: RgbImage,
    window: pymupdf.IRect,
    scale: float,
    origin: pymupdf.Point,
) -> None:
    patch = image[window.y0 : window.y1, window.x0 : window.x1]
    encoded, png = cv2.imencode(".png", cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))
    if not encoded:
        raise RuntimeError("Could not encode the erased lettering patch")
    rect = pymupdf.Rect(
        (window.x0 + origin.x) / scale,
        (window.y0 + origin.y) / scale,
        (window.x1 + origin.x) / scale,
        (window.y1 + origin.y) / scale,
    )
    page.insert_image(rect, stream=png.tobytes(), keep_proportion=False, overlay=True)
