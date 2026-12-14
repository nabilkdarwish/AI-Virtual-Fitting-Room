"""Integration tests verifying 01_Computer_Vision -> 02_Image_Processing handoff."""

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
from pose_estimation import (  # noqa: E402
    BasePoseDetector,
    LandmarkPoint,
    PoseDetectionOutput,
)
from vision_config import VisionConfig  # noqa: E402

ip = importlib.import_module("02_Image_Processing")


class _StubPoseDetector(BasePoseDetector):
    """Deterministic pose detector emitting 01_Computer_Vision LandmarkPoints for integration tests."""

    def __init__(self, include_hips: bool = True, person_present: bool = True) -> None:
        self.include_hips = include_hips
        self.person_present = person_present

    def detect(self, rgb_frame: np.ndarray) -> PoseDetectionOutput:
        h, w = rgb_frame.shape[:2]
        if not self.person_present:
            return PoseDetectionOutput(person_detected=False, overall_confidence=0.0, landmarks={})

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
            "nose": _lm(0, "nose", 0.50, 0.24),
            "left_shoulder": _lm(11, "left_shoulder", 0.62, 0.39),
            "right_shoulder": _lm(12, "right_shoulder", 0.38, 0.39),
            "left_elbow": _lm(13, "left_elbow", 0.69, 0.57),
            "right_elbow": _lm(14, "right_elbow", 0.31, 0.57),
            "left_wrist": _lm(15, "left_wrist", 0.54, 0.52),
            "right_wrist": _lm(16, "right_wrist", 0.30, 0.71),
            "left_hip": _lm(
                23, "left_hip", 0.59, 0.68 if self.include_hips else 1.05,
                conf=0.95 if self.include_hips else 0.05,
            ),
            "right_hip": _lm(
                24, "right_hip", 0.41, 0.68 if self.include_hips else 1.05,
                conf=0.95 if self.include_hips else 0.05,
            ),
        }
        return PoseDetectionOutput(person_detected=True, overall_confidence=0.96, landmarks=lms)

    def close(self) -> None:
        return None


def _build_bgr_person(height: int = 480, width: int = 640, closeup: bool = False) -> np.ndarray:
    """Create a deterministic BGR test frame matching _StubPoseDetector coordinates."""
    img = np.full((height, width, 3), (232, 225, 220), dtype=np.uint8)
    cx = width // 2
    skin_bgr = (138, 172, 224)
    hair_bgr = (28, 32, 40)
    shirt_bgr = (195, 95, 35)
    pants_bgr = (68, 52, 45)

    # head & neck
    cv2.circle(img, (cx, int(height * 0.22)), 42, hair_bgr, -1)
    cv2.circle(img, (cx, int(height * 0.24)), 34, skin_bgr, -1)
    cv2.rectangle(img, (cx - 16, int(height * 0.29)), (cx + 16, int(height * 0.37)), skin_bgr, -1)

    # torso + sleeves
    y_sh = int(height * 0.37)
    y_hip = height - 1 if closeup else int(height * 0.68)
    cv2.rectangle(img, (cx - 80, y_sh), (cx + 80, y_hip), shirt_bgr, -1)
    cv2.line(img, (cx - 80, y_sh + 15), (cx - 122, int(height * 0.57)), shirt_bgr, 22)
    cv2.line(img, (cx + 80, y_sh + 15), (cx + 122, int(height * 0.57)), shirt_bgr, 22)

    # forearms & hands (left hand overlapping torso)
    cv2.line(img, (cx - 122, int(height * 0.57)), (cx - 128, int(height * 0.71)), skin_bgr, 16)
    cv2.circle(img, (cx - 128, int(height * 0.71)), 15, skin_bgr, -1)
    cv2.line(img, (cx + 122, int(height * 0.57)), (int(width * 0.54), int(height * 0.52)), skin_bgr, 16)
    cv2.circle(img, (int(width * 0.54), int(height * 0.52)), 16, skin_bgr, -1)

    if not closeup:
        cv2.rectangle(img, (cx - 66, y_hip), (cx - 10, height - 10), pants_bgr, -1)
        cv2.rectangle(img, (cx + 10, y_hip), (cx + 66, height - 10), pants_bgr, -1)
    return img


def test_cv_to_ip_handoff_tuple_unwraps_all_landmarks_and_protects_skin() -> None:
    """Direct FrameResult.to_handoff_tuple() -> 02_Image_Processing must extract all 33/visible landmarks."""
    bgr = _build_bgr_person(closeup=False)
    fp = FrameProcessor(
        config=VisionConfig(headless=True, mirror_flip=False, smoothing_method="none"),
        detector=_StubPoseDetector(include_hips=True),
    )
    pipe = ip.ImageProcessingPipeline(config=ip.DEFAULT_CONFIG)
    try:
        cv_res = fp.process_frame(bgr)
        frame_rgb, keypoints_dict = cv_res.to_handoff_tuple()

        assert frame_rgb is not None
        assert "landmarks_33" in keypoints_dict

        out = pipe.process_frame(
            frame_rgb,
            keypoints_dict=keypoints_dict,
            segmentation_method="grabcut",
            target_part="upper",
        )
        mapped = out["keypoints_resized"]
        for expected in (
            "nose",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "chest",
            "waist",
            "shoulder_center",
            "hip_center",
        ):
            assert expected in mapped, f"Missing unwrapped landmark from 01_CV handoff: {expected}"

        # face and left wrist overlapping the torso must stay strictly protected
        nx, ny = map(int, map(round, mapped["nose"]))
        wx, wy = map(int, map(round, mapped["left_wrist"]))
        assert out["preserve_mask"][ny, nx] == 255
        assert out["agnostic_mask"][ny, nx] == 0
        assert out["preserve_mask"][wy, wx] == 255
        assert out["agnostic_mask"][wy, wx] == 0
        assert np.count_nonzero(out["upper_clothing_mask"]) > 2000
    finally:
        pipe.close()
        fp.close()


def test_process_cv_result_bridge_handles_closeup_clipped_hips() -> None:
    """Close-up webcam shots (hips clipped) reuse Youssef's estimated hip_center cleanly."""
    bgr = _build_bgr_person(closeup=True)
    fp = FrameProcessor(
        config=VisionConfig(headless=True, mirror_flip=False, smoothing_method="none"),
        detector=_StubPoseDetector(include_hips=False),
    )
    pipe = ip.ImageProcessingPipeline(config=ip.DEFAULT_CONFIG)
    try:
        cv_res = fp.process_frame(bgr)
        assert cv_res.person_detected is True
        assert cv_res.torso_metrics is not None

        out = pipe.process_cv_result(
            cv_res,
            segmentation_method="grabcut",
            catalog_clothing_type="Tops",
        )
        assert out["cv_person_detected"] is True
        assert out["cv_torso_metrics"] is not None
        assert "left_shoulder" in out["keypoints_resized"]
        assert "right_shoulder" in out["keypoints_resized"]
        assert "left_hip" not in out["keypoints_resized"]  # invisible clipped hip excluded
        assert "hip_center" in out["keypoints_resized"]  # Youssef's close-up estimate preserved
        assert out["active_target"] == "upper"
        assert np.count_nonzero(out["upper_clothing_mask"]) > 1500
    finally:
        pipe.close()
        fp.close()


def test_process_cv_result_handles_no_person_frame_gracefully() -> None:
    """Empty/no-person frames flow through 01_CV -> 02_IP without exceptions."""
    blank_bgr = np.full((360, 480, 3), 180, dtype=np.uint8)
    fp = FrameProcessor(
        config=VisionConfig(headless=True, mirror_flip=False, smoothing_method="none"),
        detector=_StubPoseDetector(person_present=False),
    )
    pipe = ip.ImageProcessingPipeline(config=ip.DEFAULT_CONFIG)
    try:
        cv_res = fp.process_frame(blank_bgr)
        out = pipe.process_cv_result(cv_res)
        assert out["cv_person_detected"] is False
        assert out["keypoints_resized"] == {}
        assert np.count_nonzero(out["agnostic_mask"]) == 0
    finally:
        pipe.close()
        fp.close()
