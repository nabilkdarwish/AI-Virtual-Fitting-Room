"""Unit tests for garment_loader.py and garment_alignment.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
CV_DIR = MODULE_DIR.parent / "01_Computer_Vision"
for p in (str(MODULE_DIR), str(CV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from garment_alignment import (
    GarmentAligner,
    compute_garment_alignment,
    extract_pixel_keypoints,
)
from garment_loader import GarmentLoader, load_garment_from_array
from tryon_config import TryOnConfig


def _make_synthetic_shirt_rgb(h: int = 240, w: int = 200) -> np.ndarray:
    """Create a navy blue T-shirt with a white chest stripe on a white studio background."""
    img = np.full((h, w, 3), 252, dtype=np.uint8)
    # Torso rectangle
    img[40:210, 50:150] = (28, 52, 110)
    # Sleeves
    img[45:110, 20:55] = (28, 52, 110)
    img[45:110, 145:180] = (28, 52, 110)
    # Collar cutout (studio white)
    img[40:58, 82:118] = (252, 252, 252)
    # Interior white stripe (must NOT be removed by border-flood background removal!)
    img[105:125, 65:135] = (250, 250, 250)
    return img


def _make_synthetic_shirt_rgba(h: int = 200, w: int = 180) -> np.ndarray:
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[30:170, 40:140, :3] = (180, 40, 55)
    rgba[30:170, 40:140, 3] = 255
    return rgba


def test_garment_loader_removes_studio_bg_and_preserves_interior_white() -> None:
    shirt_rgb = _make_synthetic_shirt_rgb()
    loaded = load_garment_from_array(shirt_rgb, clothing_type="Tops")

    assert loaded.rgb.ndim == 3 and loaded.rgb.shape[2] == 3
    assert loaded.rgba.shape == (loaded.height, loaded.width, 4)
    assert loaded.alpha.dtype == np.float32
    assert 0.0 <= float(loaded.alpha.min()) <= float(loaded.alpha.max()) <= 1.0
    assert loaded.bg_method_used in ("border_flood", "grabcut")

    # Corners of cropped garment should be transparent background, center stripe opaque foreground
    cy, cx = loaded.height // 2, loaded.width // 2
    assert loaded.mask[cy, cx] == 255
    assert "left_shoulder" in loaded.anchors
    assert "right_shoulder" in loaded.anchors
    assert loaded.anchors["left_shoulder"][0] < loaded.anchors["right_shoulder"][0]


def test_garment_loader_preserves_existing_alpha_channel() -> None:
    shirt_rgba = _make_synthetic_shirt_rgba()
    loaded = load_garment_from_array(shirt_rgba, clothing_type="Tops")

    assert loaded.bg_method_used == "alpha_channel"
    assert loaded.height < 200 and loaded.width < 180  # Tightly cropped
    assert int(np.count_nonzero(loaded.mask)) > 5000


def test_extract_pixel_keypoints_supports_cv_landmark_point() -> None:
    from pose_estimation import LandmarkPoint

    lm = {
        "left_shoulder": LandmarkPoint(
            name="left_shoulder",
            x=0.6,
            y=0.3,
            z=0.0,
            pixel_x=307,
            pixel_y=154,
            confidence=0.95,
            visible=True,
        ),
        "right_shoulder": LandmarkPoint(
            name="right_shoulder",
            x=0.4,
            y=0.3,
            z=0.0,
            pixel_x=205,
            pixel_y=154,
            confidence=0.92,
            visible=True,
        ),
        "hidden_point": LandmarkPoint(
            name="hidden_point",
            x=0.5,
            y=0.5,
            z=0.0,
            pixel_x=256,
            pixel_y=256,
            confidence=0.1,
            visible=False,
        ),
    }

    extracted = extract_pixel_keypoints(lm, frame_width=512, frame_height=512)
    assert extracted["left_shoulder"] == (307.0, 154.0)
    assert extracted["right_shoulder"] == (205.0, 154.0)
    assert "hidden_point" not in extracted


def test_alignment_mirror_invariance_and_quad_ordering() -> None:
    loaded = load_garment_from_array(_make_synthetic_shirt_rgb())
    landmarks_normal = {
        "left_shoulder": (320.0, 140.0),
        "right_shoulder": (192.0, 142.0),
        "left_hip": (305.0, 320.0),
        "right_hip": (207.0, 322.0),
    }
    landmarks_mirrored = {
        "left_shoulder": (192.0, 142.0),
        "right_shoulder": (320.0, 140.0),
        "left_hip": (207.0, 322.0),
        "right_hip": (305.0, 320.0),
    }

    a1 = compute_garment_alignment(loaded, landmarks_normal, (512, 512, 3))
    a2 = compute_garment_alignment(loaded, landmarks_mirrored, (512, 512, 3))

    assert a1.valid and a2.valid
    assert a1.status == "OK"
    assert a1.target_quad is not None and a2.target_quad is not None
    # Left quad edge must always stay to the left of right quad edge
    assert a1.target_quad[0, 0] < a1.target_quad[1, 0]
    assert a2.target_quad[0, 0] < a2.target_quad[1, 0]
    assert np.allclose(a1.target_quad, a2.target_quad, atol=1e-3)


def test_alignment_estimates_hips_on_closeup_laptop_webcam() -> None:
    loaded = load_garment_from_array(_make_synthetic_shirt_rgb())
    shoulders_only = {
        "left_shoulder": (340.0, 200.0),
        "right_shoulder": (180.0, 200.0),
    }
    alignment = compute_garment_alignment(loaded, shoulders_only, (512, 512, 3))
    assert alignment.valid
    assert alignment.status == "ESTIMATED_HIPS"
    assert alignment.target_height_px > alignment.target_width_px * 0.7


def test_alignment_falls_back_to_person_mask() -> None:
    loaded = load_garment_from_array(_make_synthetic_shirt_rgb())
    person_mask = np.zeros((512, 512), dtype=np.uint8)
    person_mask[60:470, 160:352] = 255

    alignment = compute_garment_alignment(
        loaded, landmarks=None, frame_shape=(512, 512, 3), person_mask=person_mask
    )
    assert alignment.valid
    assert alignment.status == "ESTIMATED_FROM_MASK"


def test_temporal_smoothing_reduces_step_jump() -> None:
    loaded = load_garment_from_array(_make_synthetic_shirt_rgb())
    cfg = TryOnConfig(alignment_smoothing_alpha=0.5, enable_temporal_smoothing=True)
    aligner = GarmentAligner(config=cfg)

    kp1 = {
        "left_shoulder": (320.0, 140.0),
        "right_shoulder": (200.0, 140.0),
        "left_hip": (310.0, 320.0),
        "right_hip": (210.0, 320.0),
    }
    kp2 = {
        "left_shoulder": (340.0, 140.0),
        "right_shoulder": (220.0, 140.0),
        "left_hip": (330.0, 320.0),
        "right_hip": (230.0, 320.0),
    }

    a1 = aligner.align(loaded, kp1, (512, 512, 3), apply_smoothing=True)
    a2 = aligner.align(loaded, kp2, (512, 512, 3), apply_smoothing=True)

    assert not a1.smoothed
    assert a2.smoothed
    # With alpha=0.5, a +20px X shift should be damped to ~+10px on the next frame
    dx = a2.center_px[0] - a1.center_px[0]
    assert 8.0 <= dx <= 12.0


def test_garment_loader_caches_file_loads(tmp_path: Path) -> None:
    img_path = tmp_path / "shirt.png"
    from PIL import Image

    Image.fromarray(_make_synthetic_shirt_rgba()).save(img_path)
    loader = GarmentLoader()
    g1 = loader.load(img_path, clothing_type="Tops")
    g2 = loader.load(img_path, clothing_type="Tops")
    assert g1 is g2

    # Overwriting the file with different content/size must invalidate cache
    bigger = np.zeros((220, 200, 4), dtype=np.uint8)
    bigger[20:200, 20:180, :3] = (40, 160, 80)
    bigger[20:200, 20:180, 3] = 255
    Image.fromarray(bigger).save(img_path)
    g3 = loader.load(img_path, clothing_type="Tops")
    assert g3 is not g1


def test_vertical_offset_moves_quad_and_points_equally() -> None:
    loaded = load_garment_from_array(_make_synthetic_shirt_rgb())
    kp = {
        "left_shoulder": (320.0, 140.0),
        "right_shoulder": (200.0, 140.0),
        "left_hip": (310.0, 320.0),
        "right_hip": (210.0, 320.0),
    }
    a0 = compute_garment_alignment(loaded, kp, (512, 512, 3), config=TryOnConfig(vertical_offset_ratio=0.0))
    a1 = compute_garment_alignment(loaded, kp, (512, 512, 3), config=TryOnConfig(vertical_offset_ratio=0.10))

    assert a0.valid and a1.valid
    assert a0.target_points is not None and a1.target_points is not None
    assert a0.target_quad is not None and a1.target_quad is not None

    pts_dy = float(np.mean(a1.target_points[:, 1] - a0.target_points[:, 1]))
    quad_dy = float(np.mean(a1.target_quad[:, 1] - a0.target_quad[:, 1]))
    assert abs(pts_dy - quad_dy) < 1e-2


def test_non_finite_landmarks_are_safely_ignored() -> None:
    kp = {
        "left_shoulder": (float("nan"), 140.0),
        "right_shoulder": (200.0, float("inf")),
        "nose": (256.0, 90.0),
    }
    extracted = extract_pixel_keypoints(kp, frame_width=512, frame_height=512)
    assert "left_shoulder" not in extracted
    assert "right_shoulder" not in extracted
    assert extracted["nose"] == (256.0, 90.0)


def test_aligner_resets_temporal_state_across_resolution_changes() -> None:
    loaded = load_garment_from_array(_make_synthetic_shirt_rgb())
    aligner = GarmentAligner(TryOnConfig(alignment_smoothing_alpha=0.2))
    kp_small = {
        "left_shoulder": (320.0, 140.0),
        "right_shoulder": (200.0, 140.0),
        "left_hip": (310.0, 320.0),
        "right_hip": (210.0, 320.0),
    }
    kp_large = {k: (v[0] * 2.0, v[1] * 2.0) for k, v in kp_small.items()}

    a1 = aligner.align(loaded, kp_small, (512, 512, 3), apply_smoothing=True)
    a2 = aligner.align(loaded, kp_large, (1024, 1024, 3), apply_smoothing=True)
    assert not a1.smoothed
    assert not a2.smoothed  # Resolution change must reset EMA instead of mixing 512px & 1024px!
    assert a2.center_px[0] > 450.0
