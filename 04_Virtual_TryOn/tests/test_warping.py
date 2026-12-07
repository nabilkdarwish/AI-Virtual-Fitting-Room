"""Unit tests for garment_warping.py (TPS, Perspective, and Affine warping)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from garment_alignment import GarmentAlignment, compute_garment_alignment
from garment_loader import load_garment_from_array
from garment_warping import (
    GarmentWarper,
    warp_garment_affine,
    warp_garment_perspective,
    warp_garment_tps,
)
from tryon_config import TryOnConfig


def _sample_garment():
    rgba = np.zeros((220, 180, 4), dtype=np.uint8)
    rgba[20:200, 35:145, :3] = (30, 110, 180)
    rgba[25:85, 10:40, :3] = (30, 110, 180)
    rgba[25:85, 140:170, :3] = (30, 110, 180)
    rgba[20:200, 35:145, 3] = 255
    rgba[25:85, 10:40, 3] = 255
    rgba[25:85, 140:170, 3] = 255
    return load_garment_from_array(rgba, clothing_type="Tops")


def _sample_landmarks():
    return {
        "left_shoulder": (325.0, 145.0),
        "right_shoulder": (187.0, 150.0),
        "left_hip": (305.0, 330.0),
        "right_hip": (207.0, 332.0),
    }


@pytest.mark.parametrize("method", ["tps", "perspective", "affine"])
def test_all_warping_methods_produce_valid_torso_placement(method: str) -> None:
    garment = _sample_garment()
    alignment = compute_garment_alignment(garment, _sample_landmarks(), (512, 512, 3))
    warper = GarmentWarper(TryOnConfig(warping_method=method))
    warped = warper.warp(garment, alignment, (512, 512, 3))

    assert warped.method_used == method
    assert warped.rgb.shape == (512, 512, 3)
    assert warped.alpha.shape == (512, 512)
    assert warped.rgba.shape == (512, 512, 4)
    assert warped.mask.shape == (512, 512)
    assert np.isfinite(warped.alpha).all()
    assert 0.0 <= float(warped.alpha.min()) <= float(warped.alpha.max()) <= 1.0

    # Warped garment must cover the center of the chest (~256, 230) and remain off image corners
    assert warped.alpha[230, 256] > 0.7
    assert warped.alpha[5, 5] == 0.0
    assert warped.alpha[505, 505] == 0.0
    assert int(np.count_nonzero(warped.mask)) > 10000


def test_tps_handles_tilted_pose_without_artifacts() -> None:
    garment = _sample_garment()
    tilted_kp = {
        "left_shoulder": (330.0, 165.0),
        "right_shoulder": (195.0, 130.0),
        "left_hip": (290.0, 345.0),
        "right_hip": (185.0, 320.0),
    }
    alignment = compute_garment_alignment(garment, tilted_kp, (512, 512, 3))
    assert alignment.valid

    warped = warp_garment_tps(garment, alignment, (512, 512, 3))
    assert warped.method_used == "tps"
    assert int(np.count_nonzero(warped.mask)) > 8000
    assert warped.alpha[0, 0] == 0.0
    assert warped.alpha[0, 511] == 0.0


def test_invalid_alignment_returns_empty_warped() -> None:
    garment = _sample_garment()
    invalid = GarmentAlignment(valid=False, status="INSUFFICIENT_LANDMARKS")
    warped = GarmentWarper().warp(garment, invalid, (256, 256, 3))

    assert warped.method_used == "empty"
    assert int(np.count_nonzero(warped.mask)) == 0
    assert float(warped.alpha.max()) == 0.0
