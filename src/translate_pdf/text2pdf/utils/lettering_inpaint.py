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
    INPAINT_GRADIENT_EDGE_BLUR,
    INPAINT_GRADIENT_EDGE_DEPTH,
    INPAINT_GRADIENT_FLAT_PAPER_PERCENTILE,
    INPAINT_GRADIENT_FLAT_TOLERANCE,
    INPAINT_GRADIENT_KEPT_PERCENTILE,
    INPAINT_GRADIENT_MAXIMUM_COLOR,
    INPAINT_GRADIENT_MAXIMUM_EDGE_ERROR,
    INPAINT_GRADIENT_MAXIMUM_FIT_ERROR,
    INPAINT_GRADIENT_MAXIMUM_FLAT_SHARE,
    INPAINT_GRADIENT_MAXIMUM_GRAIN,
    INPAINT_GRADIENT_MAXIMUM_INTERIOR_ERROR,
    INPAINT_GRADIENT_MINIMUM_GRAIN,
    INPAINT_GRADIENT_MINIMUM_RANGE,
    INPAINT_GRADIENT_PADDING,
    INPAINT_INK_TOLERANCE,
    INPAINT_MAX_PIXELS,
    INPAINT_MAXIMUM_INK_FRACTION,
    INPAINT_MAXIMUM_SLACK,
    INPAINT_MINIMUM_SLACK,
    INPAINT_OUTLINE_DARK_TONE,
    INPAINT_OUTLINE_EDGE,
    INPAINT_OUTLINE_MINIMUM_SHARE,
    INPAINT_OUTLINE_MINIMUM_STROKE_RATIO,
    INPAINT_OUTLINE_MINIMUM_STROKE_SHARE,
    INPAINT_OUTLINE_MINIMUM_TONE,
    INPAINT_OUTLINE_REACH,
    INPAINT_OUTLINE_WIDTH,
    INPAINT_PIXELS_PER_POINT,
    INPAINT_RADIUS,
    INPAINT_SLACK_RATIO,
    INPAINT_TEXTURE_DETAIL_RATIO,
    INPAINT_TEXTURE_MATCH_TOLERANCE,
    INPAINT_TEXTURE_SEARCH,
    INPAINT_TONE_DENSITY,
    INPAINT_TONE_DOT_SIZE,
)
from .visible_text import has_visible_text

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
    """Tell whether a page is a picture, with or without hidden OCR text."""
    return bool(page.get_images()) and not has_visible_text(page)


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
    difference = background - crop.astype(np.int16)
    if background.mean() > 128 and _is_colored(reach_pixels):
        # Light patterns on colored paper, such as stripes, are not lettering.
        distance = difference.max(axis=2)
    else:
        distance = np.abs(difference).max(axis=2)
    ink = (distance > INPAINT_INK_TOLERANCE).astype(np.uint8)
    count, raw_labels, stats, centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=8, ltype=cv2.CV_32S
    )
    # CV_32S is int32; OpenCV's stubs allow floating-point labels too.
    labels = cast(NDArray[np.int32], raw_labels)
    if _is_screentone(labels, stats, areas):
        if _copy_texture(image, areas) or _fill_outlined_strokes(crop, areas):
            return True, window
        return False, None
    region_ink = ink[region.y0 : region.y1, region.x0 : region.x1]
    if float(region_ink.mean()) > INPAINT_MAXIMUM_INK_FRACTION:
        return (True, window) if _fill_outlined_strokes(crop, areas) else (False, None)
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
    elif not _fill_outlined_strokes(crop, areas):
        crop[:] = cv2.inpaint(crop, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return True, window


def _fill_dotted_gradient(crop: RgbImage, areas: _RegionWindow) -> bool:
    """Refill the erase box of a dotted gradient with a fitted, grained surface.

    Return False, changing nothing, when the surroundings are not one gradient or
    the box does not continue it.
    """
    region, reach = areas.region, areas.reach
    height, width = crop.shape[:2]
    if _has_flat_paper(crop, region):
        return False
    ring = _area_mask(crop.shape[:2], reach) & ~_area_mask(crop.shape[:2], region)
    if not ring.any() or _is_colored(crop[ring]):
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
    interior = (slice(region.y0, region.y1), slice(region.x0, region.x1))
    difference = np.abs(local[interior].mean(axis=2) - surface[interior].mean(axis=2))
    if float(np.median(difference)) > INPAINT_GRADIENT_MAXIMUM_INTERIOR_ERROR:
        return False
    if not _continues_around(crop, surface, box, areas.pixels_per_point):
        return False
    texture = _side_grain(crop.astype(np.float64) - surface, box)
    crop[box.y0 : box.y1, box.x0 : box.x1] = np.clip(
        surface[box.y0 : box.y1, box.x0 : box.x1] + texture, 0, 255
    )
    return True


def _continues_around(
    crop: RgbImage,
    surface: NDArray[np.float64],
    box: pymupdf.IRect,
    pixels_per_point: float,
) -> bool:
    """Return whether a surface has the tone found just outside each side of a box.

    Where it differs, the filled box would stand out as a rectangle.
    """
    height, width = crop.shape[:2]
    kernel = max(3, round(INPAINT_GRADIENT_EDGE_BLUR * pixels_per_point) | 1)
    tones = cv2.medianBlur(crop, kernel).mean(axis=2)
    difference = np.abs(tones - surface.mean(axis=2))
    depth = max(1, round(INPAINT_GRADIENT_EDGE_DEPTH * pixels_per_point))
    rows, columns = slice(box.y0, box.y1), slice(box.x0, box.x1)
    sides = (
        difference[max(0, box.y0 - depth) : box.y0, columns],
        difference[box.y1 : min(height, box.y1 + depth), columns],
        difference[rows, max(0, box.x0 - depth) : box.x0],
        difference[rows, box.x1 : min(width, box.x1 + depth)],
    )
    return all(
        float(np.median(side)) <= INPAINT_GRADIENT_MAXIMUM_EDGE_ERROR
        for side in sides
        if side.size
    )


def _is_colored(pixels: NDArray[np.uint8]) -> bool:
    """Return whether a place is printed in color, where tones are not dotted."""
    spread = pixels.max(axis=1).astype(np.int16) - pixels.min(axis=1)
    return float(np.median(spread)) > INPAINT_GRADIENT_MAXIMUM_COLOR


def _has_flat_paper(crop: RgbImage, region: pymupdf.IRect) -> bool:
    """Return whether one even tone fills most of the box behind its lettering."""
    tones = crop[region.y0 : region.y1, region.x0 : region.x1].mean(axis=2)
    paper = np.percentile(tones, INPAINT_GRADIENT_FLAT_PAPER_PERCENTILE)
    near = np.abs(tones - paper) <= INPAINT_GRADIENT_FLAT_TOLERANCE
    return float(near.mean()) > INPAINT_GRADIENT_MAXIMUM_FLAT_SHARE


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


def _fill_outlined_strokes(crop: RgbImage, areas: _RegionWindow) -> bool:
    """Paint over dark strokes drawn with a light outline.

    The outline stays where it blends into light surroundings. On dark ones it
    would show the shape of the old letters, so it goes with them. Return False, changing nothing, when the lettering has no such outline.
    """
    scale = areas.pixels_per_point
    tones = crop.mean(axis=2)
    ink = (tones < INPAINT_OUTLINE_MINIMUM_TONE - INPAINT_INK_TOLERANCE).astype(np.uint8)
    count, raw_labels, raw_stats, raw_centroids = cv2.connectedComponentsWithStats(
        ink, connectivity=8, ltype=cv2.CV_32S
    )
    labels = cast(NDArray[np.int32], raw_labels)
    stats = cast(NDArray[np.int32], raw_stats)
    centroids = cast(NDArray[np.float64], raw_centroids)
    dot = (INPAINT_TONE_DOT_SIZE * scale) ** 2
    strokes = _lettering_labels(count, stats, centroids, areas.region, areas.reach)
    thick = [label for label in strokes if int(stats[label][cv2.CC_STAT_AREA]) > dot]
    sizes = [int(stats[label][cv2.CC_STAT_AREA]) for label in thick]
    # Letters leave paper between them, unlike a solid block of artwork.
    if not thick or sum(sizes) > INPAINT_MAXIMUM_INK_FRACTION * areas.region.get_area():
        return False
    if _is_light_lettering(tones, areas.region, sum(sizes)):
        return False
    # Strokes stand close together, so a neighbor does not count as a background.
    strong = np.isin(labels, thick).astype(np.uint8)
    # Leave out the edge of the strokes too, which fades on a coarse scan.
    others = cv2.dilate(strong, _disc(INPAINT_OUTLINE_EDGE * scale)) > 0
    around = cv2.dilate(strong, _disc(INPAINT_OUTLINE_WIDTH * scale)) > 0
    around &= ~others & (tones >= INPAINT_OUTLINE_MINIMUM_TONE)
    if not around.any():
        return False
    paper = np.median(crop[around], axis=0)
    light = np.abs(crop - paper).max(axis=2) <= INPAINT_INK_TOLERANCE
    shares = [_outline_share(labels, light, label, stats, others, scale) for label in thick]
    if float(np.average(shares, weights=sizes)) < INPAINT_OUTLINE_MINIMUM_SHARE:
        return False
    outlined = [
        label
        for label, share in zip(thick, shares, strict=True)
        if share >= INPAINT_OUTLINE_MINIMUM_STROKE_SHARE
    ]
    large = np.isin(labels, outlined).astype(np.uint8)
    near = cv2.dilate(large, _disc(INPAINT_OUTLINE_REACH * scale))
    # Readings printed beside the text may lie just outside its box.
    small = [
        label
        for label in np.unique(labels[near > 0]).tolist()
        if label
        and int(stats[label][cv2.CC_STAT_AREA]) <= dot
        and near[labels == label].all()
    ]
    glyphs = np.isin(labels, outlined + small).astype(np.uint8)
    letters = glyphs | (cv2.dilate(glyphs, _disc(INPAINT_OUTLINE_REACH * scale)) & light)
    beyond = cv2.dilate(letters, _disc(INPAINT_OUTLINE_REACH * scale)) > 0
    letters = cv2.dilate(letters, _disc(INPAINT_OUTLINE_EDGE * scale))
    beyond &= letters == 0
    if beyond.any() and float(np.median(tones[beyond])) < INPAINT_OUTLINE_DARK_TONE:
        crop[:] = cv2.inpaint(crop, letters, INPAINT_RADIUS, cv2.INPAINT_TELEA)
        return True
    mask = np.asarray(cv2.dilate(glyphs, _disc(INPAINT_OUTLINE_WIDTH * scale)), np.bool_)
    mask &= (ink == 0) | (glyphs > 0)
    crop[mask] = paper.astype(np.uint8)
    return True


def _is_light_lettering(
    tones: NDArray[np.floating], region: pymupdf.IRect, stroke_area: int
) -> bool:
    """Return whether the dark shapes are only the holes of light letters.

    Letters like "O" in white on black enclose some black, which then looks like a
    dark stroke with a light outline.
    """
    inside = tones[region.y0 : region.y1, region.x0 : region.x1]
    if float(np.median(inside)) >= INPAINT_OUTLINE_DARK_TONE:
        return False
    light_area = int(np.count_nonzero(inside >= INPAINT_OUTLINE_MINIMUM_TONE))
    return stroke_area < light_area * INPAINT_OUTLINE_MINIMUM_STROKE_RATIO


def _outline_share(
    labels: NDArray[np.int32],
    light: NDArray[np.bool_],
    label: int,
    stats: NDArray[np.int32],
    others: NDArray[np.bool_],
    scale: float,
) -> float:
    """Return how much of the background just around a stroke is its outline."""
    radius = max(1, round(INPAINT_OUTLINE_WIDTH * scale))
    x, y, width, height = (int(value) for value in stats[label][:4])
    area = (
        slice(max(0, y - radius - 1), y + height + radius + 1),
        slice(max(0, x - radius - 1), x + width + radius + 1),
    )
    stroke = (labels[area] == label).astype(np.uint8)
    ring = (cv2.dilate(stroke, _disc(radius)) > 0) & ~others[area]
    if not ring.any():
        return 1.0
    return float(np.mean(light[area][ring]))


def _disc(radius: float) -> NDArray[np.uint8]:
    size = 2 * max(1, round(radius)) + 1
    return np.asarray(
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)), dtype=np.uint8
    )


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
