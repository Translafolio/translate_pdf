import cv2
import numpy as np
import pymupdf
import pytest

from translate_pdf.ocr2pdf.model.metadata import BoundingBox
from translate_pdf.text2pdf.utils import lettering_inpaint
from translate_pdf.text2pdf.utils.lettering_inpaint import inpaint_scanned_lettering

# Pages are 100 x 100 points and render at 3 pixels per point, so image
# pixels below line up with rendered pixels.
SIZE = 300
GLYPHS = [(125, 140, 135, 160), (145, 140, 155, 160), (165, 140, 172, 160)]
REGION = BoundingBox(40, 44, 20, 12)


def _scan(pixels: np.ndarray) -> tuple[pymupdf.Document, pymupdf.Page]:
    document = pymupdf.open()
    page = document.new_page(width=100, height=100)
    encoded, png = cv2.imencode(".png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
    assert encoded
    page.insert_image(page.rect, stream=png.tobytes())
    return document, page


def _render(page: pymupdf.Page) -> np.ndarray:
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(3, 3), alpha=False)
    return np.frombuffer(pixmap.samples_mv, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)


def _white() -> np.ndarray:
    return np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)


def _draw_glyphs(pixels: np.ndarray) -> np.ndarray:
    for x0, y0, x1, y1 in GLYPHS:
        pixels[y0:y1, x0:x1] = 0
    return pixels


def test_scan_detection_needs_images_without_native_text() -> None:
    document, page = _scan(_white())
    assert lettering_inpaint.is_scanned_page(page)
    page.insert_text((10, 10), "hidden", render_mode=3)
    assert lettering_inpaint.is_scanned_page(page)
    page.insert_text((10, 10), "text")
    assert not lettering_inpaint.is_scanned_page(page)
    document.close()


def test_no_regions_or_regions_outside_the_page_change_nothing() -> None:
    document, page = _scan(_white())
    assert inpaint_scanned_lettering(page, []) == []
    assert inpaint_scanned_lettering(page, [BoundingBox(500, 500, 10, 10)]) == []
    assert len(page.get_images()) == 1
    document.close()


def test_flat_lettering_is_removed_and_crossing_lines_are_kept() -> None:
    pixels = _draw_glyphs(_white())
    # A border line crossing the erase box leaves it, so it is not lettering.
    pixels[:, 177:180] = 0
    document, page = _scan(pixels)

    assert inpaint_scanned_lettering(page, [REGION]) == []

    rendered = _render(page)
    assert len(page.get_images()) == 2
    assert rendered[150, 130].min() > 230
    assert rendered[150, 178].max() < 40
    document.close()


def test_blank_regions_are_handled_without_a_patch() -> None:
    document, page = _scan(_white())
    assert inpaint_scanned_lettering(page, [REGION]) == []
    assert len(page.get_images()) == 1
    document.close()


def test_mostly_ink_regions_are_left_for_flat_redaction() -> None:
    pixels = _white()
    pixels[132:168, 120:180] = 0
    document, page = _scan(pixels)
    assert inpaint_scanned_lettering(page, [REGION]) == [REGION]
    document.close()


def test_lettering_on_busy_artwork_is_inpainted() -> None:
    pixels = _draw_glyphs(_white())
    # Artwork lines beside the box make the surroundings too busy for a flat fill.
    pixels[:, 105:115] = 0
    pixels[:, 185:195] = 0
    document, page = _scan(pixels)

    assert inpaint_scanned_lettering(page, [REGION]) == []

    rendered = _render(page)
    assert rendered[150, 150].min() > 128
    assert rendered[150, 110].max() < 40
    document.close()


def _tone() -> np.ndarray:
    pixels = _white()
    for y in range(0, SIZE, 6):
        for x in range(0, SIZE, 6):
            pixels[y : y + 2, x : x + 2] = 0
    return pixels


def test_lettering_on_screentone_is_replaced_with_matching_tone() -> None:
    pixels = _tone()
    pixels[138:162, 120:180] = 255
    pixels = _draw_glyphs(pixels)
    document, page = _scan(pixels)

    assert inpaint_scanned_lettering(page, [REGION]) == []

    rendered = _render(page)
    patch = rendered[140:160, 125:175, 0]
    assert 0.05 < float(np.mean(patch < 128)) < 0.2
    document.close()


def test_screentone_without_a_matching_patch_is_left_unhandled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document, page = _scan(_draw_glyphs(_tone()))
    monkeypatch.setattr(lettering_inpaint, "_copy_texture", lambda *args: False)
    assert inpaint_scanned_lettering(page, [REGION]) == [REGION]
    document.close()


def _areas(
    region: tuple[int, int, int, int], reach: tuple[int, int, int, int], size: int = 40
) -> lettering_inpaint._RegionWindow:
    return lettering_inpaint._RegionWindow(
        pymupdf.IRect(0, 0, size, size), pymupdf.IRect(region), pymupdf.IRect(reach), 1, 3.0
    )


def test_copy_texture_rejects_unusable_sources() -> None:
    image = np.full((40, 40, 3), 255, dtype=np.uint8)
    # The target fills the whole image: no context to match.
    assert not lettering_inpaint._copy_texture(image, _areas((0, 0, 40, 40), (0, 0, 40, 40)))
    noise = np.random.default_rng(1).integers(0, 255, (60, 60, 3), dtype=np.uint8)
    assert not lettering_inpaint._copy_texture(noise, _areas((20, 20, 40, 40), (15, 15, 45, 45), 60))


def test_detail_check_finds_large_ink_inside_a_source() -> None:
    image = np.full((40, 40, 3), 255, dtype=np.uint8)
    image[10:30, 10:30] = 0
    area = pymupdf.IRect(0, 0, 40, 40)
    assert lettering_inpaint._has_detail(image, area, 3.0)
    assert not lettering_inpaint._has_detail(np.full((40, 40, 3), 255, dtype=np.uint8), area, 3.0)


def test_screentone_needs_a_ring_around_the_region() -> None:
    labels = np.zeros((10, 10), dtype=np.int32)
    stats = np.array([[0, 0, 10, 10, 100]], dtype=np.int32)
    assert not lettering_inpaint._is_screentone(labels, stats, _areas((0, 0, 10, 10), (0, 0, 10, 10), 10))


def _components(ink: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    count, _, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8, ltype=cv2.CV_32S)
    return count, stats, centroids


def test_frames_around_several_glyphs_are_not_lettering() -> None:
    ink = np.zeros((60, 60), dtype=np.uint8)
    cv2.rectangle(ink, (5, 5), (54, 54), 1, 1)
    for x in (15, 27, 39):
        ink[25:31, x : x + 4] = 1
    count, stats, centroids = _components(ink)
    region = pymupdf.IRect(5, 5, 55, 55)

    labels = lettering_inpaint._lettering_labels(count, stats, centroids, region, pymupdf.IRect(0, 0, 60, 60))

    assert len(labels) == 3
    # The same frame holding too few glyphs is kept as lettering.
    ink[25:31, 27:43] = 0
    count, stats, centroids = _components(ink)
    labels = lettering_inpaint._lettering_labels(count, stats, centroids, region, pymupdf.IRect(0, 0, 60, 60))
    assert len(labels) == 2


def test_lettering_filling_its_reach_is_flat_filled() -> None:
    image = np.full((40, 40, 3), 200, dtype=np.uint8)
    image[18:22, 18:22] = 0
    areas = _areas((10, 10, 30, 30), (17, 17, 23, 23))

    assert lettering_inpaint._erase_region(image, areas) == (True, areas.window)
    assert image[20, 20].min() == 200


def test_patch_encoding_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    document, page = _scan(_white())
    monkeypatch.setattr(lettering_inpaint.cv2, "imencode", lambda *args: (False, None))
    with pytest.raises(RuntimeError, match="encode"):
        lettering_inpaint._insert_patch(
            page, _white(), pymupdf.IRect(0, 0, 10, 10), 3.0, pymupdf.Point(0, 0)
        )
    document.close()


def _dotted_gradient() -> np.ndarray:
    # A left-to-right gradient with fine grain, like a printed dotted tone.
    grain = np.random.default_rng(7).integers(-16, 17, size=(SIZE, SIZE, 1))
    ramp = np.linspace(80, 200, SIZE).reshape(1, SIZE, 1)
    pixels = np.clip(ramp + grain, 0, 255).astype(np.uint8)
    return np.repeat(pixels, 3, axis=2)


def test_lettering_on_a_dotted_gradient_is_refilled_with_the_gradient() -> None:
    document, page = _scan(_draw_glyphs(_dotted_gradient()))

    assert inpaint_scanned_lettering(page, [REGION]) == []

    rendered = _render(page).astype(np.int16)
    # The glyphs are gone, and the fill follows the gradient across the box.
    assert rendered[140:160, 125:172].min() > 60
    assert rendered[150, 170, 0] > rendered[150, 127, 0]
    document.close()


def test_side_grain_without_room_beside_the_box_is_smooth() -> None:
    grain = np.ones((10, 10, 3))

    flat = lettering_inpaint._side_grain(grain, pymupdf.IRect(1, 2, 9, 6))

    assert flat.shape == (4, 8, 3)
    assert not flat.any()


def test_side_grain_uses_the_quieter_side() -> None:
    grain = np.zeros((10, 30, 3))
    grain[:, 20:30] = 50

    side = lettering_inpaint._side_grain(grain, pymupdf.IRect(10, 2, 20, 6))

    assert side.shape == (4, 10, 3)
    assert not side.any()


def test_surroundings_that_are_not_one_gradient_are_not_refilled() -> None:
    # Four tiles at two tones: no smooth surface fits them.
    grain = np.random.default_rng(3).integers(-16, 17, size=(40, 40, 1))
    tiles = np.full((40, 40, 1), 60)
    tiles[:20, 20:] = 220
    tiles[20:, :20] = 220
    crop = np.repeat(np.clip(tiles + grain, 0, 255).astype(np.uint8), 3, axis=2)
    before = crop.copy()

    assert not lettering_inpaint._fill_dotted_gradient(
        crop, _areas((15, 15, 25, 25), (5, 5, 35, 35))
    )
    assert np.array_equal(crop, before)


def _noise(size: int = 60, seed: int = 5) -> np.ndarray:
    values = np.random.default_rng(seed).integers(0, 256, (size, size, 1))
    return np.repeat(values.astype(np.uint8), 3, axis=2)


def test_light_patterns_on_colored_paper_are_not_lettering() -> None:
    image = np.full((60, 60, 3), (255, 200, 200), dtype=np.uint8)
    image[28:32, 24:36] = 255
    image[28:32, 38:42] = 0
    areas = _areas((20, 20, 40, 40), (15, 15, 45, 45), 60)

    handled, window = lettering_inpaint._erase_region(image, areas)

    assert (handled, window) == (True, areas.window)
    # The dark glyph is erased to the paper tone; the lighter stripe stays.
    assert tuple(image[30, 40]) == (255, 200, 200)
    assert tuple(image[30, 30]) == (255, 255, 255)


def test_only_light_patterns_on_colored_paper_leave_nothing_to_erase() -> None:
    image = np.full((60, 60, 3), (255, 200, 200), dtype=np.uint8)
    image[28:32, 24:36] = 255
    before = image.copy()

    result = lettering_inpaint._erase_region(
        image, _areas((20, 20, 40, 40), (15, 15, 45, 45), 60)
    )

    assert result == (True, None)
    assert np.array_equal(image, before)


def test_lettering_beside_other_ink_is_reconstructed_by_inpainting() -> None:
    image = np.full((80, 80, 3), 200, dtype=np.uint8)
    # A thick line leaving the reach is artwork, so the surroundings are not flat.
    image[:, 25:31] = 0
    image[36:44, 36:44] = 0
    areas = _areas((30, 30, 50, 50), (25, 25, 55, 55), 80)

    assert lettering_inpaint._erase_region(image, areas) == (True, areas.window)

    assert image[40, 40].min() > 100
    assert image[40, 27].max() == 0


def test_gradient_fill_needs_a_ring_of_surroundings_to_fit() -> None:
    crop = _noise()
    before = crop.copy()

    assert not lettering_inpaint._fill_dotted_gradient(
        crop, _areas((15, 15, 45, 45), (15, 15, 45, 45))
    )
    assert np.array_equal(crop, before)


def test_gradient_fill_is_not_used_on_colored_surroundings() -> None:
    crop = np.random.default_rng(2).integers(0, 256, (60, 60, 3)).astype(np.uint8)
    crop[:, :, 1] //= 4

    assert not lettering_inpaint._fill_dotted_gradient(
        crop, _areas((20, 20, 40, 40), (10, 10, 50, 50))
    )


def test_gradient_fill_is_not_used_when_the_grain_is_too_coarse() -> None:
    crop = _noise()

    assert not lettering_inpaint._fill_dotted_gradient(
        crop, _areas((20, 20, 40, 40), (10, 10, 50, 50))
    )


def _gradient_crop(size: int = 100) -> np.ndarray:
    grain = np.random.default_rng(7).integers(-16, 17, size=(size, size, 1))
    ramp = np.linspace(80, 200, size).reshape(1, size, 1)
    return np.repeat(np.clip(ramp + grain, 0, 255).astype(np.uint8), 3, axis=2)


def test_gradient_fill_is_refused_when_the_box_does_not_continue_the_surroundings() -> None:
    crop = _gradient_crop()
    # Dark artwork fills the box where the gradient is light.
    crop[30:70, 30:70] = np.random.default_rng(1).integers(0, 60, (40, 40, 1))
    before = crop.copy()

    assert not lettering_inpaint._fill_dotted_gradient(
        crop, _areas((30, 30, 70, 70), (20, 20, 80, 80), 100)
    )
    assert np.array_equal(crop, before)


def test_gradient_fill_is_refused_when_it_would_not_match_the_tone_outside_the_box() -> None:
    crop = _gradient_crop()
    # Past the reach, the page is a flat tone the fitted surface does not reach.
    outside = np.ones((100, 100), dtype=bool)
    outside[18:78, 18:78] = False
    crop[outside] = 255
    before = crop.copy()

    assert not lettering_inpaint._fill_dotted_gradient(
        crop, _areas((30, 30, 70, 70), (18, 18, 78, 78), 100)
    )
    assert np.array_equal(crop, before)


def test_the_gradient_is_continued_when_the_tone_outside_matches() -> None:
    crop = _gradient_crop()
    crop[40:60, 40:60] = 0

    assert lettering_inpaint._fill_dotted_gradient(
        crop, _areas((35, 35, 65, 65), (20, 20, 80, 80), 100)
    )
    assert crop[50, 50].min() > 60


def test_continues_around_compares_each_side_of_the_box() -> None:
    crop = np.full((60, 60, 3), 100, dtype=np.uint8)
    surface = np.full((60, 60, 3), 100.0)
    box = pymupdf.IRect(20, 20, 40, 40)

    assert lettering_inpaint._continues_around(crop, surface, box, 3.0)
    assert not lettering_inpaint._continues_around(crop, surface + 50, box, 3.0)
    # A box at the image edge has no side beyond it to compare.
    assert lettering_inpaint._continues_around(
        crop, surface, pymupdf.IRect(0, 0, 60, 60), 3.0
    )


def _outlined_scene(background: int) -> np.ndarray:
    crop = np.full((80, 80, 3), background, dtype=np.uint8)
    crop[26:54, 24:56] = 255
    crop[32:48, 30:34] = 0
    crop[32:48, 40:44] = 0
    return crop


def test_dark_strokes_with_a_light_outline_on_dark_artwork_take_the_outline_too() -> None:
    crop = _outlined_scene(100)
    areas = _areas((20, 22, 60, 58), (14, 16, 66, 64), 80)

    assert lettering_inpaint._fill_outlined_strokes(crop, areas)

    # On dark surroundings, the old outline would show the shape of the letters.
    assert crop[40, 32].max() < 150
    assert crop[40, 28].max() < 150


def test_dark_strokes_with_a_light_outline_on_light_artwork_keep_the_paper() -> None:
    crop = _outlined_scene(235)
    areas = _areas((20, 22, 60, 58), (14, 16, 66, 64), 80)

    assert lettering_inpaint._fill_outlined_strokes(crop, areas)

    assert crop[40, 32].min() > 200


def test_outlined_strokes_need_strokes_that_are_not_blocks_of_ink() -> None:
    blank = np.full((60, 60, 3), 255, dtype=np.uint8)
    solid = np.full((60, 60, 3), 255, dtype=np.uint8)
    solid[8:52, 8:52] = 0
    areas = _areas((10, 10, 50, 50), (5, 5, 55, 55), 60)

    assert not lettering_inpaint._fill_outlined_strokes(blank, areas)
    assert not lettering_inpaint._fill_outlined_strokes(solid, areas)


def test_strokes_without_light_paper_around_them_have_no_outline() -> None:
    crop = np.full((60, 60, 3), 190, dtype=np.uint8)
    crop[25:35, 28:32] = 0
    before = crop.copy()

    assert not lettering_inpaint._fill_outlined_strokes(
        crop, _areas((10, 10, 50, 50), (5, 5, 55, 55), 60)
    )
    assert np.array_equal(crop, before)


def test_holes_inside_white_letters_on_black_are_not_dark_strokes() -> None:
    crop = np.zeros((60, 60, 3), dtype=np.uint8)
    cv2.circle(crop, (30, 30), 12, (255, 255, 255), -1)
    cv2.circle(crop, (30, 30), 6, (0, 0, 0), -1)
    before = crop.copy()

    assert not lettering_inpaint._fill_outlined_strokes(
        crop, _areas((10, 10, 50, 50), (5, 5, 55, 55), 60)
    )
    assert np.array_equal(crop, before)


def test_light_lettering_is_told_by_the_light_area_around_the_dark_shapes() -> None:
    tones = np.zeros((40, 40))
    tones[10:30, 10:30] = 255
    region = pymupdf.IRect(0, 0, 40, 40)

    # 400 light pixels against a dark shape of 100: the shape is only a hole.
    assert lettering_inpaint._is_light_lettering(tones, region, 100)
    assert not lettering_inpaint._is_light_lettering(tones, region, 300)
    # Mostly light surroundings are never light lettering.
    assert not lettering_inpaint._is_light_lettering(np.full((40, 40), 255.0), region, 1)


def test_an_outline_share_without_a_ring_around_the_stroke_counts_as_whole() -> None:
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[8:12, 8:12] = 1
    stats = np.array([[0, 0, 20, 20, 384], [8, 8, 4, 4, 16]], dtype=np.int32)
    light = np.zeros((20, 20), dtype=np.bool_)
    others = np.ones((20, 20), dtype=np.bool_)

    assert lettering_inpaint._outline_share(labels, light, 1, stats, others, 3.0) == 1.0
    assert (
        lettering_inpaint._outline_share(
            labels, light, 1, stats, np.zeros((20, 20), dtype=np.bool_), 3.0
        )
        == 0.0
    )
