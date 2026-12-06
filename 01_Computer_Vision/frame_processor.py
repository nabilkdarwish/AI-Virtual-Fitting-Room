"""Human presence verification and bounding-box extraction (`human_detection.py`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    from .pose_estimation import (
        CORE_TORSO_LANDMARKS,
        LandmarkPoint,
        clamp01,
        normalized_to_pixel,
    )
except ImportError:
    from pose_estimation import (
        CORE_TORSO_LANDMARKS,
        LandmarkPoint,
        clamp01,
        normalized_to_pixel,
    )


@dataclass
class HumanDetectionResult:
    """Person visibility, torso coverage, and tight padded bounding box."""

    detected: bool
    confidence: float
    torso_visible: bool
    visible_landmark_count: int
    status_code: str
    bbox_norm: tuple[float, float, float, float] | None = None
    bbox_px: tuple[int, int, int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": bool(self.detected),
            "confidence": round(float(self.confidence), 4),
            "torso_visible": bool(self.torso_visible),
            "visible_landmark_count": int(self.visible_landmark_count),
            "status_code": self.status_code,
            "bbox_norm": (
                {
                    "x_min": round(self.bbox_norm[0], 6),
                    "y_min": round(self.bbox_norm[1], 6),
                    "x_max": round(self.bbox_norm[2], 6),
                    "y_max": round(self.bbox_norm[3], 6),
                }
                if self.bbox_norm is not None
                else None
            ),
            "bbox_px": (
                {
                    "x_min": int(self.bbox_px[0]),
                    "y_min": int(self.bbox_px[1]),
                    "x_max": int(self.bbox_px[2]),
                    "y_max": int(self.bbox_px[3]),
                }
                if self.bbox_px is not None
                else None
            ),
        }


class HumanDetector:
    """Verifies whether a user stands in view and bounds their silhouette."""

    def __init__(
        self, bbox_padding_norm: float = 0.06, min_visible_points: int = 3
    ) -> None:
        self.bbox_padding_norm = float(bbox_padding_norm)
        self.min_visible_points = int(min_visible_points)

    def detect_human(
        self,
        person_detected_flag: bool,
        overall_confidence: float,
        landmarks: dict[str, LandmarkPoint],
        frame_width: int,
        frame_height: int,
    ) -> HumanDetectionResult:
        visible_pts = [pt for pt in landmarks.values() if pt.visible]
        vis_count = len(visible_pts)
        torso_visible = all(
            k in landmarks and landmarks[k].visible for k in CORE_TORSO_LANDMARKS
        )

        if not person_detected_flag or vis_count == 0:
            return HumanDetectionResult(
                detected=False,
                confidence=0.0,
                torso_visible=False,
                visible_landmark_count=0,
                status_code="NO_PERSON_DETECTED",
            )

        if vis_count < self.min_visible_points:
            return HumanDetectionResult(
                detected=False,
                confidence=overall_confidence,
                torso_visible=torso_visible,
                visible_landmark_count=vis_count,
                status_code="LOW_CONFIDENCE",
            )

        xs = [pt.x for pt in visible_pts]
        ys = [pt.y for pt in visible_pts]
        pad = self.bbox_padding_norm
        x_min = clamp01(min(xs) - pad)
        y_min = clamp01(min(ys) - pad)
        x_max = clamp01(max(xs) + pad)
        y_max = clamp01(max(ys) + pad)

        px_min, py_min = normalized_to_pixel(x_min, y_min, frame_width, frame_height)
        px_max, py_max = normalized_to_pixel(x_max, y_max, frame_width, frame_height)

        status = "OK" if torso_visible else "TORSO_PARTIALLY_OUT_OF_FRAME"
        return HumanDetectionResult(
            detected=True,
            confidence=overall_confidence,
            torso_visible=torso_visible,
            visible_landmark_count=vis_count,
            status_code=status,
            bbox_norm=(x_min, y_min, x_max, y_max),
            bbox_px=(px_min, py_min, px_max, py_max),
        )
