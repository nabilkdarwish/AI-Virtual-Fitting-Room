"""Unit tests for TryOnRefinerUNet, NeuralTryOnRefiner, and sleeve-safe garment anchors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from garment_loader import detect_garment_anchors  # noqa: E402
from neural_refiner import NeuralTryOnRefiner, TryOnRefinerUNet  # noqa: E402


def test_long_sleeve_garment_anchors_ignore_disconnected_hanging_sleeves() -> None:
    """Hanging sleeves at waist height must not pull waist control points outside the torso."""
    mask = np.zeros((240, 240), dtype=np.uint8)
    # Shoulder bridge connecting sleeves and torso
    mask[25:75, 20:220] = 255
    # Central torso (x in 75..165)
    mask[25:225, 75:165] = 255
    # Disconnected hanging left & right long sleeves (x in 15..45 and 195..225)
    mask[75:210, 15:45] = 255
    mask[75:210, 195:225] = 255

    anchors = detect_garment_anchors(mask)
    wl_x, _ = anchors["left_waist"]
    wr_x, _ = anchors["right_waist"]
    assert 70.0 <= wl_x <= 82.0, f"Expected central torso left waist ~75, got {wl_x}"
    assert 158.0 <= wr_x <= 170.0, f"Expected central torso right waist ~165, got {wr_x}"


def test_tryon_refiner_unet_forward_and_checkpoint_inference(tmp_path: Path) -> None:
    model = TryOnRefinerUNet(in_channels=10, base_channels=16, dropout=0.1)
    x = torch.randn(2, 10, 128, 128)
    wp_rgb = torch.rand(2, 3, 128, 128)
    wp_a = torch.rand(2, 1, 128, 128)

    comp, rend, cmask = model(x, wp_rgb, wp_a)
    assert comp.shape == (2, 3, 128, 128)
    assert rend.shape == (2, 3, 128, 128)
    assert cmask.shape == (2, 1, 128, 128)
    assert float(comp.detach().min()) >= 0.0 and float(comp.detach().max()) <= 1.0

    # Save tiny temporary checkpoint and verify strict preserve_mask protection on inference
    ckpt_path = tmp_path / "tiny_refiner.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "base_channels": 16,
            "input_size": 128,
            "metrics": {"best_val_ssim": 0.90},
        },
        ckpt_path,
    )
    refiner = NeuralTryOnRefiner(checkpoint_path=ckpt_path, prefer_cuda=False)
    assert refiner.available is True

    person = np.full((256, 256, 3), 200, dtype=np.uint8)
    person[20:80, 90:166] = (210, 170, 145)  # Protected face
    agnostic = person.copy()
    agnostic[90:220, 75:180] = 128
    warped = np.full((256, 256, 3), (30, 80, 210), dtype=np.uint8)
    warped_a = np.zeros((256, 256), dtype=np.float32)
    warped_a[90:220, 75:180] = 1.0
    ag_mask = np.zeros((256, 256), dtype=np.uint8)
    ag_mask[90:220, 75:180] = 255
    preserve = np.zeros((256, 256), dtype=np.uint8)
    preserve[20:80, 90:166] = 255
    person_mask = np.zeros((256, 256), dtype=np.uint8)
    person_mask[20:240, 70:186] = 255

    out = refiner.refine(person, agnostic, warped, warped_a, ag_mask, preserve, person_mask)
    assert out is not None
    assert out.image.shape == person.shape
    # Protected face center must stay 100% original skin color
    assert np.array_equal(out.image[50, 128], person[50, 128])
    # Background corner outside person mask must stay 100% original
    assert np.array_equal(out.image[5, 5], person[5, 5])
