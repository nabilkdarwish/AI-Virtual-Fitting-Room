"""Unit and end-to-end integration tests for 04_Virtual_TryOn garment loading, alignment, warping, and AI handoff."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_DIR.parent
CV_DIR = PROJECT_ROOT / "01_Computer_Vision"

for p in (PROJECT_ROOT, MODULE_DIR, CV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from frame_processor import FrameProcessor  # noqa: E402
from pose_estimation import BasePoseDetector, LandmarkPoint, PoseDetectionOutput  # noqa: E402
from vision_config import VisionConfig  # noqa: E402

tryon = importlib.import_module("04_Virtual_TryOn")


def _synthetic_shirt_rgba(h: int = 240, w: int = 220) -> np.ndarray:
    """Create a deterministic isolated RGBA t-shirt image."""
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Torso rectangle
    rgba[30:220, 50:170, :3] = (35, 110, 210)
    rgba[30:220, 50:170, 3] = 255
    # Sleeves
    rgba[32:105, 15:55, :3] = (35, 110, 210)
    rgba[32:105, 15:55, 3] = 255
    rgba[32:105, 165:205, :3] = (35, 110, 210)
    rgba[32:105, 165:205, 3] = 255
    # Collar cutout
    cv2.ellipse(rgba, (w // 2, 30), (24, 16), 0, 0, 180, (0, 0, 0, 0), -1)
    return rgba


class _StubCVDetector(BasePoseDetector):
    def __init__(self, include_hips: bool = True) -> None:
        self.include_hips = include_hips

    def detect(self, rgb_frame: np.ndarray) -> PoseDetectionOutput:
        h, w = rgb_frame.shape[:2]

        def _lm(idx: int, name: str, nx: float, ny: float, conf: float = 0.96) -> LandmarkPoint:
            return LandmarkPoint(
                index=idx,
                name=name,
                x=nx,
                y=ny,
                z=0.0,
                pixel_x=int(round(nx * (w - 1))),
                pixel_y=int(round(ny * (h - 1))),
                confidence=conf,
                visible=conf >= 0.5,
            )

        lms = {
            "nose": _lm(0, "nose", 0.50, 0.22),
            "left_shoulder": _lm(11, "left_shoulder", 0.62, 0.37),
            "right_shoulder": _lm(12, "right_shoulder", 0.38, 0.37),
            "left_elbow": _lm(13, "left_elbow", 0.69, 0.56),
            "right_elbow": _lm(14, "right_elbow", 0.31, 0.56),
            "left_wrist": _lm(15, "left_wrist", 0.66, 0.72),
            "right_wrist": _lm(16, "right_wrist", 0.34, 0.72),
            "left_hip": _lm(
                23, "left_hip", 0.58, 0.67 if self.include_hips else 1.05,
                conf=0.95 if self.include_hips else 0.05,
            ),
            "right_hip": _lm(
                24, "right_hip", 0.42, 0.67 if self.include_hips else 1.05,
                conf=0.95 if self.include_hips else 0.05,
            ),
        }
        return PoseDetectionOutput(person_detected=True, overall_confidence=0.96, landmarks=lms)


def _synthetic_person_bgr(h: int = 480, w: int = 640) -> np.ndarray:
    img = np.full((h, w, 3), (230, 226, 222), dtype=np.uint8)
    cx = w // 2
    cv2.circle(img, (cx, 105), 36, (140, 175, 225), -1)
    cv2.rectangle(img, (cx - 82, 165), (cx + 82, 325), (185, 85, 45), -1)
    cv2.rectangle(img, (cx - 65, 325), (cx - 10, 465), (65, 50, 45), -1)
    cv2.rectangle(img, (cx + 10, 325), (cx + 65, 465), (65, 50, 45), -1)
    return img


def test_catalog_loading_categories_and_modesty_filter() -> None:
    loader = tryon.GarmentLoader()
    items = loader.load_catalog()
    assert len(items) > 100

    # All 4 categories exist
    cats = {it.target_category for it in items}
    assert {"Men", "Women", "Boys", "Girls"}.issubset(cats)

    # HD Studio garments are present and modest filter blocks swimwear/nightdress/lingerie
    hd_men = loader.list_items(target_category="Men", hd_only=True)
    assert len(hd_men) >= 10
    assert all(tryon.is_garment_modest(it.article_type, it.product_name) for it in items)
    assert not tryon.is_garment_modest("Swimwear", "Beach Swimwear")
    assert not tryon.is_garment_modest("Nightdress", "Cotton Nightdress")

    # Loading an HD garment yields valid RGBA + 12 control points
    loaded = loader.load(hd_men[0].product_id)
    assert loaded.rgba.ndim == 3 and loaded.rgba.shape[2] == 4
    assert loaded.control_points.shape == (12, 2)
    assert np.count_nonzero(loaded.alpha_mask > 20) > 1000


def test_alignment_mirror_invariant_and_closeup_safe() -> None:
    loader = tryon.GarmentLoader()
    aligner = tryon.GarmentAligner()
    garment = loader.load_from_array(_synthetic_shirt_rgba(), clothing_type="Tops")

    # Test BOTH normal and mirrored left/right shoulder ordering
    kp_normal = {
        "left_shoulder": (320.0, 170.0),
        "right_shoulder": (192.0, 170.0),
        "left_hip": (300.0, 340.0),
        "right_hip": (212.0, 340.0),
    }
    kp_mirrored = {
        "left_shoulder": (192.0, 170.0),
        "right_shoulder": (320.0, 170.0),
        "left_hip": (212.0, 340.0),
        "right_hip": (300.0, 340.0),
    }
    a1 = aligner.align(garment, kp_normal, target_shape=(512, 512))
    a2 = aligner.align(garment, kp_mirrored, target_shape=(512, 512))
    # Never twists into a bowtie: left edge always stays left of right edge on every row
    for row in range(4):
        assert a1.dst_points[row * 3, 0] < a1.dst_points[row * 3 + 2, 0]
        assert a2.dst_points[row * 3, 0] < a2.dst_points[row * 3 + 2, 0]
    np.testing.assert_allclose(a1.dst_points, a2.dst_points, atol=1e-4)

    # Close-up shot (no hips visible, only shoulders)
    kp_closeup = {"left_shoulder": (330.0, 180.0), "right_shoulder": (182.0, 180.0)}
    a_close = aligner.align(garment, kp_closeup, target_shape=(512, 512))
    assert a_close.hips_estimated is True
    assert a_close.torso_height_px > 180.0


def test_all_three_warping_modes_produce_clean_aligned_garments() -> None:
    loader = tryon.GarmentLoader()
    aligner = tryon.GarmentAligner()
    warper = tryon.GarmentWarper()
    garment = loader.load_from_array(_synthetic_shirt_rgba(), clothing_type="Tops")

    kp = {
        "left_shoulder": (325.0, 165.0),
        "right_shoulder": (187.0, 175.0),  # slight natural tilt
        "left_hip": (305.0, 340.0),
        "right_hip": (207.0, 348.0),
    }
    geom = aligner.align(garment, kp, target_shape=(512, 512))
    for mode in ("tps", "perspective", "affine"):
        res = warper.warp(garment, geom, mode=mode)
        assert res.aligned_garment_rgba.shape == (512, 512, 4)
        assert res.aligned_garment_rgb.shape == (512, 512, 3)
        assert res.aligned_garment_mask.shape == (512, 512)
        assert res.aligned_garment_alpha.dtype == np.float32
        assert np.count_nonzero(res.aligned_garment_mask) > 10000
        # Center of chest must be covered by the blue shirt
        cx, cy = int(round(geom.torso_anchors["chest"][0])), int(round(geom.torso_anchors["chest"][1]))
        assert res.aligned_garment_mask[cy, cx] == 255


def test_end_to_end_handoff_cv_ip_tryon_to_ai_models() -> None:
    """Full 01_CV -> 02_IP -> 04_TryOn -> 03_AI_Models handoff contract test."""
    bgr = _synthetic_person_bgr()
    fp = FrameProcessor(
        config=VisionConfig(headless=True, mirror_flip=False, smoothing_method="none"),
        detector=_StubCVDetector(include_hips=True),
    )
    try:
        cv_res = fp.process_frame(bgr)
        ai_inputs = tryon.prepare_inputs_for_ai_models(
            garment=_synthetic_shirt_rgba(),
            frame_or_cv_result=cv_res,
            clothing_type="Tops",
            warp_mode="tps",
            segmentation_method="grabcut",
        )
        required_keys = {
            # From 02_Image_Processing (Mohamed Metwally)
            "person_image",
            "agnostic_image",
            "clothing_mask",
            "preserve_mask",
            "person_mask",
            # From 04_Virtual_TryOn (Nabil) + 01_Computer_Vision (Youssef)
            "aligned_garment_rgb",
            "aligned_garment_rgba",
            "aligned_garment_mask",
            "aligned_garment_alpha",
            "garment_rgb",
            "garment_mask",
            "keypoints_resized",
            "keypoints_normalized",
            "torso_anchors",
            "warp_mode",
        }
        assert required_keys.issubset(ai_inputs.keys())
        assert ai_inputs["person_image"].shape == (512, 512, 3)
        assert ai_inputs["agnostic_image"].shape == (512, 512, 3)
        assert ai_inputs["aligned_garment_rgb"].shape == (512, 512, 3)
        assert ai_inputs["aligned_garment_mask"].shape == (512, 512)
        assert np.count_nonzero(ai_inputs["aligned_garment_mask"]) > 8000
        assert "left_shoulder" in ai_inputs["keypoints_resized"]
        assert "right_shoulder" in ai_inputs["keypoints_resized"]
        assert "chest" in ai_inputs["torso_anchors"]
        assert "waist" in ai_inputs["torso_anchors"]
    finally:
        fp.close()


def test_articulated_pose_following_sleeves_pants_and_kids() -> None:
    """Verify 3-part articulated pose warping for outstretched arms, pants legs, and Boys/Girls HD items."""
    loader = tryon.GarmentLoader()
    aligner = tryon.GarmentAligner()
    warper = tryon.GarmentWarper()

    # 1. Articulated long-sleeve top on wide A-pose / raised arm
    top = loader.load("HDM_W01")
    assert {"torso", "left_sleeve", "right_sleeve"}.issubset(top.parts.keys())
    kp_apose = {
        "nose": (256.0, 120.0),
        "left_shoulder": (310.0, 185.0),
        "right_shoulder": (202.0, 185.0),
        "left_elbow": (385.0, 255.0),   # wide outstretched arm!
        "right_elbow": (127.0, 255.0),  # wide outstretched arm!
        "left_wrist": (425.0, 325.0),
        "right_wrist": (87.0, 325.0),
        "left_hip": (292.0, 340.0),
        "right_hip": (220.0, 340.0),
    }
    geom_top = aligner.align(top, kp_apose, target_shape=(512, 512))
    assert len(geom_top.articulated_parts) == 3
    warped_top = warper.warp(top, geom_top, mode="tps")
    # Outstretched left & right elbows MUST be covered by the articulated sleeves!
    assert warped_top.aligned_garment_mask[255, 385] == 255
    assert warped_top.aligned_garment_mask[255, 127] == 255

    # 2. Articulated Pants (Men + Boys + Girls) on wide-stance legs
    kp_full = {
        **kp_apose,
        "left_knee": (315.0, 415.0),
        "right_knee": (197.0, 415.0),
        "left_ankle": (330.0, 495.0),
        "right_ankle": (182.0, 495.0),
    }
    for gid in ("HDM_B01", "HDB_B01", "HDG_B01"):
        pants = loader.load(gid)
        assert pants.clothing_type == "Bottoms"
        assert {"pelvis", "left_leg", "right_leg"}.issubset(pants.parts.keys())
        geom_p = aligner.align(pants, kp_full, target_shape=(512, 512))
        assert len(geom_p.articulated_parts) == 3
        warped_p = warper.warp(pants, geom_p, mode="tps")
        # Both wide-stance knees MUST be covered while space between legs stays clean
        assert warped_p.aligned_garment_mask[415, 315] == 255
        assert warped_p.aligned_garment_mask[415, 197] == 255
        assert warped_p.aligned_garment_mask[470, 256] == 0

    # 3. Kids HD Tops exist and decompose cleanly
    for gid in ("HDB_T01", "HDG_T01"):
        kid_top = loader.load(gid)
        assert {"torso", "left_sleeve", "right_sleeve"}.issubset(kid_top.parts.keys())


def test_galabeya_onepiece_and_real_garment_lengths() -> None:
    """Verify full-length one-piece Galabeya/Dresses and cropped/regular/longline top hem scaling."""
    loader = tryon.GarmentLoader()
    aligner = tryon.GarmentAligner()
    kp_full = {
        "nose": (256.0, 90.0),
        "left_shoulder": (300.0, 155.0),
        "right_shoulder": (212.0, 155.0),
        "left_elbow": (322.0, 225.0),
        "right_elbow": (190.0, 225.0),
        "left_wrist": (326.0, 285.0),
        "right_wrist": (186.0, 285.0),
        "left_hip": (286.0, 275.0),
        "right_hip": (226.0, 275.0),
        "left_knee": (286.0, 385.0),
        "right_knee": (226.0, 385.0),
        "left_ankle": (286.0, 480.0),
        "right_ankle": (226.0, 480.0),
    }

    cropped = loader.load("HDW052")
    regular = loader.load("HDM028")
    kurta = loader.load("HDM003")
    galabeya = loader.load("HDM004")
    long_dress = loader.load("HDW011")

    assert galabeya.clothing_type == "Dresses"
    assert long_dress.clothing_type == "Dresses"

    def _hem_y(garment: tryon.LoadedGarment) -> float:
        geom = aligner.align(garment, kp_full, target_shape=(512, 512))
        if geom.articulated_parts:
            for part in geom.articulated_parts:
                if part.name == "torso":
                    return float(part.dst_points[-1, 1])
        return float(geom.dst_points[-1, 1])

    y_crop = _hem_y(cropped)
    y_reg = _hem_y(regular)
    y_kurta = _hem_y(kurta)
    y_dress = _hem_y(long_dress)
    y_galabeya = _hem_y(galabeya)

    assert y_crop < y_reg - 10.0
    assert y_reg + 25.0 < y_kurta < y_dress
    assert y_galabeya > kp_full["left_knee"][1] + 15.0
