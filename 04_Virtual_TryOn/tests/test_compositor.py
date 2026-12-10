"""Unit tests for rendering.py and compositor.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from compositor import GarmentCompositor, composite_garment, restore_to_original_frame
from garment_alignment import compute_garment_alignment
from garment_loader import load_garment_from_array
from garment_warping import warp_garment_tps
from rendering import GarmentRenderer
from tryon_config import TryOnConfig


def _build_synthetic_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[float, float]]]:
    """Create a 512x512 RGB person frame, person_mask, and preserve_mask (head + hand)."""
    frame = np.full((512, 512, 3), 215, dtype=np.uint8)
    person_mask = np.zeros((512, 512), dtype=np.uint8)
    preserve_mask = np.zeros((512, 512), dtype=np.uint8)

    # Head region (skin color, protected)
    frame[50:130, 216:296] = (210, 170, 145)
    person_mask[50:130, 216:296] = 255
    preserve_mask[50:130, 216:296] = 255

    # Torso region (old green shirt)
    frame[130:350, 175:337] = (70, 150, 80)
    person_mask[130:350, 175:337] = 255

    # Foreground hand resting across chest (skin color, protected)
    frame[220:260, 235:275] = (215, 172, 148)
    preserve_mask[220:260, 235:275] = 255

    landmarks = {
        "left_shoulder": (320.0, 145.0),
        "right_shoulder": (192.0, 145.0),
        "left_hip": (305.0, 335.0),
        "right_hip": (207.0, 335.0),
    }
    return frame, person_mask, preserve_mask, landmarks


def _make_red_garment():
    rgba = np.zeros((200, 180, 4), dtype=np.uint8)
    rgba[20:180, 30:150, :3] = (200, 35, 45)
    rgba[20:180, 30:150, 3] = 255
    return load_garment_from_array(rgba, clothing_type="Tops")


def test_renderer_applies_lighting_shading_and_bounded_shadow() -> None:
    frame, person_mask, _, landmarks = _build_synthetic_scene()
    garment = _make_red_garment()
    alignment = compute_garment_alignment(garment, landmarks, frame.shape)
    warped = warp_garment_tps(garment, alignment, frame.shape)

    renderer = GarmentRenderer(TryOnConfig())
    rendered = renderer.render(warped, frame, person_mask=person_mask)

    assert rendered.rgb.shape == frame.shape
    assert rendered.alpha.shape == (512, 512)
    assert 0.65 <= rendered.lighting_gain <= 1.40
    # Contact shadow must never leak onto background corner
    assert rendered.contact_shadow[5, 5] == 0.0
    assert rendered.shading_map.shape == (512, 512)


@pytest.mark.parametrize("blend_mode", ["feathered", "alpha", "seamless"])
def test_compositor_protects_head_and_hands_in_front_of_garment(blend_mode: str) -> None:
    frame, person_mask, preserve_mask, landmarks = _build_synthetic_scene()
    garment = _make_red_garment()
    cfg = TryOnConfig(blend_mode=blend_mode)
    alignment = compute_garment_alignment(garment, landmarks, frame.shape)
    warped = warp_garment_tps(garment, alignment, frame.shape)
    rendered = GarmentRenderer(cfg).render(warped, frame, person_mask=person_mask)

    result = composite_garment(
        person_rgb=frame,
        rendered=rendered,
        person_mask=person_mask,
        preserve_mask=preserve_mask,
        config=cfg,
    )

    assert result.image.shape == frame.shape
    assert result.occluded_ratio > 0.0

    # Hand pixel in the middle of the chest must remain skin-colored, NOT red shirt
    hand_pixel = result.image[240, 255]
    assert np.allclose(hand_pixel, frame[240, 255], atol=15)

    # Exposed torso pixel (away from hand) must now be predominantly red (new garment)
    torso_pixel = result.image[185, 255]
    assert int(torso_pixel[0]) > int(torso_pixel[1]) + 40

    # Background corner must remain untouched
    assert np.array_equal(result.image[10, 10], frame[10, 10])


def test_restore_to_original_frame_preserves_native_aspect_ratio() -> None:
    original_rgb = np.full((720, 1280, 3), 180, dtype=np.uint8)
    original_rgb[40:160, 580:700] = (200, 165, 140)  # Face

    # Simulate 02_Image_Processing 512x512 letterbox transform
    scale = 512 / 1280
    new_w, new_h = 512, int(round(720 * scale))  # 512x288
    pad_top = (512 - new_h) // 2
    transform_info = {
        "scale": scale,
        "pad_left": 0,
        "pad_right": 0,
        "pad_top": pad_top,
        "pad_bottom": 512 - new_h - pad_top,
        "new_width": new_w,
        "new_height": new_h,
        "src_width": 1280,
        "src_height": 720,
    }

    comp_512 = np.zeros((512, 512, 3), dtype=np.uint8)
    comp_512[pad_top + 100 : pad_top + 220, 210:300] = (190, 30, 40)
    alpha_512 = np.zeros((512, 512), dtype=np.float32)
    alpha_512[pad_top + 100 : pad_top + 220, 210:300] = 1.0

    restored = restore_to_original_frame(original_rgb, comp_512, alpha_512, transform_info)
    assert restored.shape == (720, 1280, 3)
    # Face pixel outside garment alpha stays 100% original crisp resolution
    assert np.array_equal(restored[80, 640], original_rgb[80, 640])
    # Garment center in native coords gets painted red
    assert restored[400, 640, 0] > 170


def test_restore_to_original_frame_matches_image_processing_resized_keys() -> None:
    """Regression test: 02_Image_Processing.resize_with_padding emits resized_width/resized_height."""
    original_rgb = np.full((720, 1280, 3), 180, dtype=np.uint8)
    scale = 512.0 / 1280.0
    resized_w, resized_h = 512, 288
    pad_top = (512 - resized_h) // 2  # 112

    # Exact key set returned by 02_Image_Processing/preprocessing.py::resize_with_padding
    transform_info = {
        "scale": scale,
        "pad_left": 0,
        "pad_top": pad_top,
        "resized_width": resized_w,
        "resized_height": resized_h,
        "src_width": 1280,
        "src_height": 720,
    }

    # Paint garment in the lower half of the active 288px image region (rows 144..260 -> native y 360..650)
    comp_512 = np.zeros((512, 512, 3), dtype=np.uint8)
    comp_512[pad_top + 144 : pad_top + 260, 200:312] = (20, 200, 40)
    alpha_512 = np.zeros((512, 512), dtype=np.float32)
    alpha_512[pad_top + 144 : pad_top + 260, 200:312] = 1.0

    restored = restore_to_original_frame(original_rgb, comp_512, alpha_512, transform_info)
    assert restored.shape == (720, 1280, 3)
    # Row 300 (native y < 360) must remain untouched gray background (no upward shift onto face!)
    assert np.array_equal(restored[300, 640], original_rgb[300, 640])
    # Row 600 (native y inside 360..650) must be painted green (no bottom truncation!)
    assert restored[600, 640, 1] > 180
    assert restored[600, 640, 0] < 40

