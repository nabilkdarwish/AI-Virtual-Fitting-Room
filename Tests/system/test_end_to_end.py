"""System-level end-to-end tests covering full laptop webcam scenarios and run.py CLI."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CV_DIR = PROJECT_ROOT / "01_Computer_Vision"
TRYON_DIR = PROJECT_ROOT / "04_Virtual_TryOn"
for path_str in (str(PROJECT_ROOT), str(TRYON_DIR), str(CV_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from pose_estimation import LandmarkPoint  # noqa: E402
from run import run_single_photo  # noqa: E402
from tryon_config import TryOnConfig  # noqa: E402
from tryon_engine import TryOnEngine  # noqa: E402


def _make_seated_closeup_16x9() -> tuple[np.ndarray, dict[str, LandmarkPoint]]:
    """Simulate a 1280x720 seated laptop webcam close-up where hips & wrists are out of frame."""
    h, w = 720, 1280
    frame = np.full((h, w, 3), 232, dtype=np.uint8)
    # Head + neck
    cv2.ellipse(frame, (640, 185), (78, 95), 0, 0, 360, (205, 165, 140), -1)
    cv2.rectangle(frame, (600, 270), (680, 345), (205, 165, 140), -1)
    # Upper-body torso extending cleanly down to the bottom edge of the webcam frame
    cv2.rectangle(frame, (455, 340), (825, 720), (65, 75, 92), -1)

    pts = {
        "nose": (640, 185),
        "left_shoulder": (785, 375),
        "right_shoulder": (495, 375),
    }
    landmarks = {
        name: LandmarkPoint(
            name=name,
            x=px / w,
            y=py / h,
            z=0.0,
            pixel_x=px,
            pixel_y=py,
            confidence=0.96,
            visible=True,
        )
        for name, (px, py) in pts.items()
    }
    return frame, landmarks


def _make_shirt(rgb_color: tuple[int, int, int]) -> np.ndarray:
    img = np.full((260, 220, 3), 255, dtype=np.uint8)
    img[32:232, 50:170] = rgb_color
    img[38:112, 16:55] = rgb_color
    img[38:112, 165:204] = rgb_color
    return img


def test_closeup_seated_webcam_no_shift_and_no_synthetic_chest_holes() -> None:
    """
    End-to-end regression test for a seated 16:9 laptop webcam user:
    - Missing hips trigger ESTIMATED_HIPS cleanly.
    - Missing wrists never inject synthetic circular holes into preserve_mask on the chest.
    - Native 1280x720 restoration keeps the garment anchored on the chest without shifting onto the face.
    """
    frame_rgb, landmarks = _make_seated_closeup_16x9()
    garment_blue = _make_shirt((30, 85, 210))

    engine = TryOnEngine(
        config=TryOnConfig(
            warping_method="tps",
            blend_mode="feathered",
            segmentation_method="otsu",
        )
    )
    try:
        res = engine.process_frame(
            frame=frame_rgb,
            garment=garment_blue,
            clothing_type="Tops",
            external_landmarks=landmarks,
            is_live_video=True,
            return_intermediates=True,
        )
        assert res.success is True
        assert res.alignment_status == "ESTIMATED_HIPS"
        assert res.final_frame.shape == (720, 1280, 3)

        # Face center stays untouched original skin tone
        assert np.allclose(res.final_frame[185, 640], frame_rgb[185, 640], atol=15)

        # Chest center & lower chest must carry the blue shirt (not shifted up or punched with holes)
        for chest_y in (470, 560, 640):
            px = res.final_frame[chest_y, 640]
            assert int(px[2]) > int(px[0]) + 40, f"Expected blue garment at y={chest_y}, got {px}"

        # Pose overlay is cropped back to natural 16:9 aspect ratio (width > height)
        pose_vis = res.intermediates["pose_overlay"]
        assert pose_vis.shape[1] > pose_vis.shape[0]
    finally:
        engine.close()


def test_rapid_garment_switching_and_reset_stability() -> None:
    frame_rgb, landmarks = _make_seated_closeup_16x9()
    red_shirt = _make_shirt((205, 35, 45))
    green_shirt = _make_shirt((35, 185, 70))

    engine = TryOnEngine(config=TryOnConfig(segmentation_method="otsu"))
    try:
        r1 = engine.process_frame(frame_rgb, red_shirt, external_landmarks=landmarks)
        engine.reset_session()
        r2 = engine.process_frame(frame_rgb, green_shirt, external_landmarks=landmarks)

        assert r1.success and r2.success
        assert int(r1.final_frame[500, 640, 0]) > int(r1.final_frame[500, 640, 1]) + 40
        assert int(r2.final_frame[500, 640, 1]) > int(r2.final_frame[500, 640, 0]) + 40
    finally:
        engine.close()


def test_run_py_single_photo_cli_end_to_end(tmp_path: Path) -> None:
    frame_rgb, _ = _make_seated_closeup_16x9()
    shirt_rgb = _make_shirt((190, 45, 55))

    photo_path = tmp_path / "person.png"
    garment_path = tmp_path / "shirt.png"
    out_fast = tmp_path / "out_fast.png"
    out_ai = tmp_path / "out_ai.png"

    Image.fromarray(frame_rgb).save(photo_path)
    Image.fromarray(shirt_rgb).save(garment_path)

    rc_fast = run_single_photo(str(photo_path), str(garment_path), str(out_fast), mode="fast_warp")
    assert rc_fast == 0
    assert out_fast.is_file()
    saved_fast = np.array(Image.open(out_fast).convert("RGB"))
    assert saved_fast.shape == frame_rgb.shape

    rc_ai = run_single_photo(str(photo_path), str(garment_path), str(out_ai), mode="ai_enhanced")
    assert rc_ai == 0
    assert out_ai.is_file()
    saved_ai = np.array(Image.open(out_ai).convert("RGB"))
    assert saved_ai.shape == frame_rgb.shape
