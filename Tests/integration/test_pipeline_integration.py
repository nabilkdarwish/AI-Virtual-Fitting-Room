"""End-to-end integration tests across 01_Computer_Vision, 02_Image_Processing, and 04_Virtual_TryOn."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CV_DIR = PROJECT_ROOT / "01_Computer_Vision"
TRYON_DIR = PROJECT_ROOT / "04_Virtual_TryOn"
for p in (str(TRYON_DIR), str(CV_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pose_estimation import LandmarkPoint
from tryon_config import TryOnConfig
from tryon_engine import TryOnEngine, apply_tryon


def _make_person_frame(h: int = 720, w: int = 1280) -> tuple[np.ndarray, dict[str, LandmarkPoint]]:
    """Create a realistic 16:9 laptop webcam test frame with a centered person & Youssef's LandmarkPoints."""
    frame = np.full((h, w, 3), 235, dtype=np.uint8)
    # Head
    cv2.ellipse(frame, (640, 150), (60, 75), 0, 0, 360, (205, 165, 140), -1)
    # Torso wearing a dark gray shirt
    cv2.rectangle(frame, (520, 225), (760, 520), (75, 85, 95), -1)
    # Arms
    cv2.rectangle(frame, (455, 240), (520, 510), (205, 165, 140), -1)
    cv2.rectangle(frame, (760, 240), (825, 510), (205, 165, 140), -1)
    # Lower body
    cv2.rectangle(frame, (535, 520), (745, 710), (45, 55, 85), -1)

    pts = {
        "nose": (640, 145),
        "left_shoulder": (745, 245),
        "right_shoulder": (535, 245),
        "left_elbow": (795, 375),
        "right_elbow": (485, 375),
        "left_wrist": (795, 495),
        "right_wrist": (485, 495),
        "left_hip": (725, 515),
        "right_hip": (555, 515),
    }
    landmarks = {
        name: LandmarkPoint(
            name=name,
            x=px / w,
            y=py / h,
            z=0.0,
            pixel_x=px,
            pixel_y=py,
            confidence=0.95,
            visible=True,
        )
        for name, (px, py) in pts.items()
    }
    return frame, landmarks


def _make_catalog_shirt() -> np.ndarray:
    img = np.full((260, 220, 3), 255, dtype=np.uint8)
    img[35:230, 50:170] = (195, 35, 50)  # Crimson red shirt
    img[40:110, 18:55] = (195, 35, 50)
    img[40:110, 165:202] = (195, 35, 50)
    return img


def test_full_pipeline_integrates_cv_image_processing_and_tryon() -> None:
    frame_rgb, landmarks = _make_person_frame()
    garment_rgb = _make_catalog_shirt()

    cfg = TryOnConfig(
        warping_method="tps",
        blend_mode="feathered",
        segmentation_method="otsu",  # Deterministic & fast without requiring TFLite weights
    )
    engine = TryOnEngine(config=cfg)
    try:
        status = engine.get_module_status()
        assert status["01_Computer_Vision"]["connected"] is True
        assert status["02_Image_Processing"]["connected"] is True
        assert status["04_Virtual_TryOn"]["connected"] is True

        result = engine.process_frame(
            frame=frame_rgb,
            garment=garment_rgb,
            clothing_type="Tops",
            external_landmarks=landmarks,
            return_intermediates=True,
        )

        assert result.success is True
        assert result.final_frame.shape == frame_rgb.shape
        assert result.mode_used == "fast_warp_tps"
        assert result.segmentation_method == "otsu"
        assert result.timings_ms["total_ms"] > 0.0
        assert "pose_overlay" in result.intermediates
        assert "person_mask" in result.intermediates
        assert "agnostic_image" in result.intermediates
        assert "warped_garment" in result.intermediates

        # Chest center must now reflect the crimson garment color
        chest_px = result.final_frame[340, 640]
        assert int(chest_px[0]) > int(chest_px[2]) + 35

        # Face center must remain protected skin tone (NOT overwritten by red shirt)
        face_px = result.final_frame[145, 640]
        assert np.allclose(face_px, frame_rgb[145, 640], atol=15)
    finally:
        engine.close()


def test_live_webcam_bgr_flow_and_apply_tryon_helper() -> None:
    frame_rgb, _ = _make_person_frame(h=480, w=640)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    garment_rgb = _make_catalog_shirt()

    cfg = TryOnConfig(warping_method="perspective", segmentation_method="otsu")
    engine = TryOnEngine(config=cfg)
    try:
        res = engine.process_bgr_frame(
            frame_bgr=frame_bgr,
            garment=garment_rgb,
            mirror_flip=True,
            is_live_video=True,
        )
        assert res.final_frame.shape == (480, 640, 3)
        assert res.success is True
    finally:
        engine.close()

    dressed = apply_tryon(
        frame=frame_rgb,
        garment_path=garment_rgb,
        clothing_type="Tops",
        config=TryOnConfig(segmentation_method="otsu"),
    )
    assert isinstance(dressed, np.ndarray)
    assert dressed.shape == frame_rgb.shape
