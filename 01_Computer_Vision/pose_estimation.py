"""MediaPipe Pose estimation extracting all 33 body landmarks plus torso anchors."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from .vision_config import VisionConfig
except ImportError:
    from vision_config import VisionConfig


# Full 33 MediaPipe Pose landmarks (0..32)
MEDIAPIPE_33_LANDMARKS: dict[int, str] = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

CORE_TORSO_LANDMARKS = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
)

UPPER_BODY_LANDMARKS = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
)

POSE_CONNECTIONS: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("left_wrist", "left_thumb"),
    ("left_wrist", "left_index"),
    ("left_wrist", "left_pinky"),
    ("left_index", "left_pinky"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("right_wrist", "right_thumb"),
    ("right_wrist", "right_index"),
    ("right_wrist", "right_pinky"),
    ("right_index", "right_pinky"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_ankle", "left_foot_index"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_ankle", "right_foot_index"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("mouth_left", "mouth_right"),
)


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def normalized_to_pixel(
    x_norm: float,
    y_norm: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Project normalized [0, 1] coordinates safely into pixel indices."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            f"Frame dimensions must be positive, got ({frame_width}, {frame_height})."
        )
    px = min(frame_width - 1, max(0, int(round(clamp01(x_norm) * (frame_width - 1)))))
    py = min(frame_height - 1, max(0, int(round(clamp01(y_norm) * (frame_height - 1)))))
    return px, py


@dataclass
class RawLandmark:
    index: int
    name: str
    x: float
    y: float
    z: float
    confidence: float


@dataclass
class PoseDetectionOutput:
    person_detected: bool
    overall_confidence: float
    landmarks: dict[str, RawLandmark] = field(default_factory=dict)


@dataclass
class LandmarkPoint:
    """Tracked landmark with normalized [0, 1] and pixel coordinates plus confidence."""

    name: str
    x: float
    y: float
    z: float
    pixel_x: int
    pixel_y: int
    confidence: float
    visible: bool = True
    smoothed: bool = False
    index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "normalized": {
                "x": round(self.x, 6),
                "y": round(self.y, 6),
                "z": round(self.z, 6),
            },
            "pixel": {"x": int(self.pixel_x), "y": int(self.pixel_y)},
            "confidence": round(self.confidence, 4),
            "visible": bool(self.visible),
            "smoothed": bool(self.smoothed),
        }


@dataclass
class TorsoMetrics:
    """Derived upper-body anchors (shoulders, chest, waist, hips) for garment alignment."""

    shoulder_center_norm: tuple[float, float]
    shoulder_center_px: tuple[int, int]
    chest_center_norm: tuple[float, float]
    chest_center_px: tuple[int, int]
    waist_center_norm: tuple[float, float]
    waist_center_px: tuple[int, int]
    hip_center_norm: tuple[float, float]
    hip_center_px: tuple[int, int]
    shoulder_width_norm: float
    shoulder_width_px: float
    torso_height_norm: float
    torso_height_px: float
    shoulder_tilt_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "shoulder_center_norm": {
                "x": round(self.shoulder_center_norm[0], 6),
                "y": round(self.shoulder_center_norm[1], 6),
            },
            "shoulder_center_px": {
                "x": int(self.shoulder_center_px[0]),
                "y": int(self.shoulder_center_px[1]),
            },
            "chest_center_norm": {
                "x": round(self.chest_center_norm[0], 6),
                "y": round(self.chest_center_norm[1], 6),
            },
            "chest_center_px": {
                "x": int(self.chest_center_px[0]),
                "y": int(self.chest_center_px[1]),
            },
            "waist_center_norm": {
                "x": round(self.waist_center_norm[0], 6),
                "y": round(self.waist_center_norm[1], 6),
            },
            "waist_center_px": {
                "x": int(self.waist_center_px[0]),
                "y": int(self.waist_center_px[1]),
            },
            "hip_center_norm": {
                "x": round(self.hip_center_norm[0], 6),
                "y": round(self.hip_center_norm[1], 6),
            },
            "hip_center_px": {
                "x": int(self.hip_center_px[0]),
                "y": int(self.hip_center_px[1]),
            },
            "shoulder_width_norm": round(self.shoulder_width_norm, 6),
            "shoulder_width_px": round(self.shoulder_width_px, 2),
            "torso_height_norm": round(self.torso_height_norm, 6),
            "torso_height_px": round(self.torso_height_px, 2),
            "shoulder_tilt_deg": round(self.shoulder_tilt_deg, 2),
        }


def compute_torso_metrics(
    landmarks: dict[str, LandmarkPoint],
    frame_width: int,
    frame_height: int,
) -> TorsoMetrics | None:
    """Compute shoulder, chest, waist, and hip metrics when core torso points are visible."""
    if not all(k in landmarks and landmarks[k].visible for k in CORE_TORSO_LANDMARKS):
        return None

    ls = landmarks["left_shoulder"]
    rs = landmarks["right_shoulder"]
    lh = landmarks["left_hip"]
    rh = landmarks["right_hip"]

    sc_x = 0.5 * (ls.x + rs.x)
    sc_y = 0.5 * (ls.y + rs.y)
    hc_x = 0.5 * (lh.x + rh.x)
    hc_y = 0.5 * (lh.y + rh.y)

    # Anatomical chest (~30% from shoulders to hips) & waist (~82% from shoulders to hips)
    chest_x = sc_x + 0.30 * (hc_x - sc_x)
    chest_y = sc_y + 0.30 * (hc_y - sc_y)
    waist_x = sc_x + 0.82 * (hc_x - sc_x)
    waist_y = sc_y + 0.82 * (hc_y - sc_y)

    sc_px = normalized_to_pixel(sc_x, sc_y, frame_width, frame_height)
    chest_px = normalized_to_pixel(chest_x, chest_y, frame_width, frame_height)
    waist_px = normalized_to_pixel(waist_x, waist_y, frame_width, frame_height)
    hc_px = normalized_to_pixel(hc_x, hc_y, frame_width, frame_height)

    sw_norm = math.hypot(ls.x - rs.x, ls.y - rs.y)
    sw_px = math.hypot(ls.pixel_x - rs.pixel_x, ls.pixel_y - rs.pixel_y)

    th_norm = math.hypot(hc_x - sc_x, hc_y - sc_y)
    th_px = math.hypot(hc_px[0] - sc_px[0], hc_px[1] - sc_px[1])

    dx_px = float(rs.pixel_x - ls.pixel_x)
    dy_px = float(rs.pixel_y - ls.pixel_y)
    tilt_deg = (
        math.degrees(math.atan2(dy_px, dx_px))
        if (dx_px != 0.0 or dy_px != 0.0)
        else 0.0
    )

    return TorsoMetrics(
        shoulder_center_norm=(sc_x, sc_y),
        shoulder_center_px=sc_px,
        chest_center_norm=(chest_x, chest_y),
        chest_center_px=chest_px,
        waist_center_norm=(waist_x, waist_y),
        waist_center_px=waist_px,
        hip_center_norm=(hc_x, hc_y),
        hip_center_px=hc_px,
        shoulder_width_norm=sw_norm,
        shoulder_width_px=sw_px,
        torso_height_norm=th_norm,
        torso_height_px=th_px,
        shoulder_tilt_deg=tilt_deg,
    )


def compute_derived_anchors(
    landmarks: dict[str, LandmarkPoint],
    torso: TorsoMetrics | None,
) -> dict[str, LandmarkPoint]:
    """Return explicit `chest`, `waist`, `shoulder_center`, and `hip_center` anchor landmarks."""
    if torso is None:
        return {}

    core = [landmarks[k] for k in CORE_TORSO_LANDMARKS if k in landmarks]
    mean_conf = float(sum(p.confidence for p in core) / max(len(core), 1))
    mean_z = float(sum(p.z for p in core) / max(len(core), 1))
    any_smoothed = any(p.smoothed for p in core)

    return {
        "shoulder_center": LandmarkPoint(
            name="shoulder_center",
            x=torso.shoulder_center_norm[0],
            y=torso.shoulder_center_norm[1],
            z=mean_z,
            pixel_x=torso.shoulder_center_px[0],
            pixel_y=torso.shoulder_center_px[1],
            confidence=mean_conf,
            visible=True,
            smoothed=any_smoothed,
        ),
        "chest": LandmarkPoint(
            name="chest",
            x=torso.chest_center_norm[0],
            y=torso.chest_center_norm[1],
            z=mean_z,
            pixel_x=torso.chest_center_px[0],
            pixel_y=torso.chest_center_px[1],
            confidence=mean_conf,
            visible=True,
            smoothed=any_smoothed,
        ),
        "waist": LandmarkPoint(
            name="waist",
            x=torso.waist_center_norm[0],
            y=torso.waist_center_norm[1],
            z=mean_z,
            pixel_x=torso.waist_center_px[0],
            pixel_y=torso.waist_center_px[1],
            confidence=mean_conf,
            visible=True,
            smoothed=any_smoothed,
        ),
        "hip_center": LandmarkPoint(
            name="hip_center",
            x=torso.hip_center_norm[0],
            y=torso.hip_center_norm[1],
            z=mean_z,
            pixel_x=torso.hip_center_px[0],
            pixel_y=torso.hip_center_px[1],
            confidence=mean_conf,
            visible=True,
            smoothed=any_smoothed,
        ),
    }


class BasePoseDetector(ABC):
    """Abstract interface allowing MediaPipe or mock detectors in tests."""

    @abstractmethod
    def detect(self, rgb_frame: np.ndarray) -> PoseDetectionOutput:
        """Estimate body landmarks from an RGB uint8 image `(H, W, 3)`."""

    def close(self) -> None:
        """Release underlying resources."""


class PoseEstimator(BasePoseDetector):
    """MediaPipe Pose estimator extracting all 33 keypoints with upper-body priority."""

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = (config or VisionConfig()).validate()
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required for PoseEstimator. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from exc

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "pose"):
            raise RuntimeError(
                "Installed mediapipe build does not expose `mp.solutions.pose`. "
                "Install `mediapipe>=0.10.0,<0.10.30`."
            )

        self._mp = mp
        self._pose = self._create_pose()

    def _create_pose(self):
        return self._mp.solutions.pose.Pose(
            static_image_mode=bool(self.config.static_image_mode),
            model_complexity=int(self.config.model_complexity),
            smooth_landmarks=False,
            enable_segmentation=bool(self.config.enable_segmentation),
            min_detection_confidence=float(self.config.min_detection_confidence),
            min_tracking_confidence=float(self.config.min_tracking_confidence),
        )

    def reset_video_state(self) -> None:
        """Reset MediaPipe internal temporal tracking state for video streams."""
        if self.config.static_image_mode:
            return
        self.close()
        self._pose = self._create_pose()

    def detect(self, rgb_frame: np.ndarray) -> PoseDetectionOutput:
        if self._pose is None:
            raise RuntimeError("PoseEstimator is closed.")
        if rgb_frame is None or rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            raise ValueError("rgb_frame must be a valid (H, W, 3) RGB image.")

        rgb_contiguous = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        results = self._pose.process(rgb_contiguous)
        if not results or results.pose_landmarks is None:
            return PoseDetectionOutput(
                person_detected=False, overall_confidence=0.0, landmarks={}
            )

        raw_lms = results.pose_landmarks.landmark
        extracted: dict[str, RawLandmark] = {}
        for idx, name in MEDIAPIPE_33_LANDMARKS.items():
            if idx >= len(raw_lms):
                continue
            lm = raw_lms[idx]
            raw_x = float(lm.x)
            raw_y = float(lm.y)
            in_frame = (0.01 <= raw_x <= 0.99) and (0.01 <= raw_y <= 0.97)
            vis = clamp01(float(getattr(lm, "visibility", 1.0))) if in_frame else 0.0
            extracted[name] = RawLandmark(
                index=idx,
                name=name,
                x=clamp01(raw_x),
                y=clamp01(raw_y),
                z=float(lm.z),
                confidence=vis,
            )

        torso_confs = [
            extracted[k].confidence
            for k in CORE_TORSO_LANDMARKS
            if k in extracted and extracted[k].confidence > 0.0
        ]
        upper_confs = [
            extracted[k].confidence
            for k in UPPER_BODY_LANDMARKS
            if k in extracted and extracted[k].confidence > 0.0
        ]
        all_confs = [lm.confidence for lm in extracted.values() if lm.confidence > 0.0]

        if torso_confs:
            overall_conf = float(sum(torso_confs) / len(torso_confs))
        elif upper_confs:
            overall_conf = float(sum(upper_confs) / len(upper_confs))
        elif all_confs:
            overall_conf = float(sum(all_confs) / len(all_confs))
        else:
            overall_conf = 0.0

        min_vis = float(self.config.min_visibility_threshold)
        has_visible = any(lm.confidence >= min_vis for lm in extracted.values())
        person_detected = bool(has_visible and overall_conf >= min_vis * 0.5)

        if not person_detected:
            return PoseDetectionOutput(
                person_detected=False, overall_confidence=overall_conf, landmarks={}
            )

        return PoseDetectionOutput(
            person_detected=True,
            overall_confidence=clamp01(overall_conf),
            landmarks=extracted,
        )

    def close(self) -> None:
        if getattr(self, "_pose", None) is not None:
            self._pose.close()
            self._pose = None
