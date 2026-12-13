"""Unit tests for preprocessing and morphological image enhancement modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from image_enhancement import (  # noqa: E402
    dilate_mask,
    erode_mask,
    feather_mask_edges,
    refine_mask_morphology,
)
from image_processing_config import ImageProcessingConfig  # noqa: E402
from preprocessing import (  # noqa: E402
    denoise_image,
    enhance_lighting,
    preprocess_frame,
    resize_with_padding,
)


def _sample_rgb_frame(height: int = 720, width: int = 1280) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)


def test_resize_with_padding_preserves_target_shape_and_maps_keypoints() -> None:
    frame = _sample_rgb_frame(720, 1280)
    keypoints = {"left_shoulder": (400.0, 200.0), "right_shoulder": (880.0, 200.0)}

    resized, mapped, info = preprocess_frame(
        frame,
        keypoints_dict=keypoints,
        config=ImageProcessingConfig(target_width=512, target_height=512),
    )

    assert resized.shape == (512, 512, 3)
    assert resized.dtype == np.uint8
    assert info["pad_top"] > 0
    assert mapped["left_shoulder"][0] < mapped["right_shoulder"][0]
    assert 0.0 <= mapped["left_shoulder"][1] < 512.0


def test_preprocess_accepts_01_landmark_objects_and_dicts() -> None:
    class MockLandmarkPoint:
        def __init__(self, pixel_x: int, pixel_y: int, visible: bool = True) -> None:
            self.pixel_x = pixel_x
            self.pixel_y = pixel_y
            self.x = pixel_x / 1280.0
            self.y = pixel_y / 720.0
            self.visible = visible

    frame = _sample_rgb_frame(720, 1280)
    keypoints = {
        "left_shoulder": MockLandmarkPoint(420, 200, visible=True),
        "right_shoulder": {"pixel": {"x": 860, "y": 200}, "visible": True},
        "hidden_wrist": MockLandmarkPoint(0, 0, visible=False),
    }

    _, mapped, _ = preprocess_frame(frame, keypoints_dict=keypoints)
    assert "left_shoulder" in mapped
    assert "right_shoulder" in mapped
    assert "hidden_wrist" not in mapped
    assert mapped["left_shoulder"][0] < mapped["right_shoulder"][0]


def test_denoise_methods_return_same_shape_uint8() -> None:
    frame = _sample_rgb_frame(240, 320)
    for method in ("bilateral", "gaussian", "none"):
        out = denoise_image(frame, method=method)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8


def test_enhance_lighting_clahe_and_baseline() -> None:
    dark_frame = np.full((128, 128, 3), 40, dtype=np.uint8)
    dark_frame[30:90, 30:90] = 100

    clahe_out = enhance_lighting(dark_frame)
    hist_out = enhance_lighting(dark_frame, use_global_hist_eq=True)

    assert clahe_out.shape == dark_frame.shape
    assert clahe_out.dtype == np.uint8
    assert hist_out.shape == dark_frame.shape
    assert float(clahe_out.mean()) >= float(dark_frame.mean())


def test_morphology_and_feathering_clean_noise_and_normalize_alpha() -> None:
    noisy_mask = np.zeros((100, 100), dtype=np.uint8)
    noisy_mask[25:75, 25:75] = 255
    noisy_mask[45:48, 45:48] = 0  # small hole inside foreground
    noisy_mask[5, 5] = 255  # isolated single-pixel speckle

    cleaned = refine_mask_morphology(noisy_mask)
    assert cleaned[5, 5] == 0
    assert cleaned[46, 46] == 255

    dilated = dilate_mask(cleaned, kernel_size=5, iterations=1)
    eroded = erode_mask(cleaned, kernel_size=5, iterations=1)
    assert np.count_nonzero(dilated) >= np.count_nonzero(cleaned) >= np.count_nonzero(eroded)

    alpha = feather_mask_edges(cleaned)
    assert alpha.dtype == np.float32
    assert 0.0 <= float(alpha.min()) <= float(alpha.max()) <= 1.0
    assert 0.0 < float(alpha[25, 50]) < 1.0
