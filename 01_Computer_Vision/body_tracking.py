"""Continuous body tracking across consecutive frames (`body_tracking.py`)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

try:
    from .pose_estimation import CORE_TORSO_LANDMARKS, LandmarkPoint
except ImportError:
    from pose_estimation import CORE_TORSO_LANDMARKS, LandmarkPoint


@dataclass
class TrackingState:
    """Continuity metadata across sequential frames for downstream stabilization."""

    track_id: int
    status: str  # "NEW_TRACK", "TRACKING", "REACQUIRED", "LOST_TEMPORARILY", "LOST_RESET", "IDLE"
    frames_tracked: int
    consecutive_missing_frames: int
    should_reset_smoother: bool
    center_of_mass_norm: tuple[float, float] | None = None
    displacement_norm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "status": self.status,
            "frames_tracked": int(self.frames_tracked),
            "consecutive_missing_frames": int(self.consecutive_missing_frames),
            "should_reset_smoother": bool(self.should_reset_smoother),
            "center_of_mass_norm": (
                {
                    "x": round(self.center_of_mass_norm[0], 6),
                    "y": round(self.center_of_mass_norm[1], 6),
                }
                if self.center_of_mass_norm is not None
                else None
            ),
            "displacement_norm": round(float(self.displacement_norm), 6),
        }


class BodyTracker:
    """Maintains identity/continuity of the person standing before the mirror."""

    def __init__(self, max_missing_frames: int = 5) -> None:
        self.max_missing_frames = int(max_missing_frames)
        self._track_id = 0
        self._active = False
        self._frames_tracked = 0
        self._missing_count = 0
        self._prev_center: tuple[float, float] | None = None

    def reset(self) -> None:
        self._track_id = 0
        self._active = False
        self._frames_tracked = 0
        self._missing_count = 0
        self._prev_center = None

    @staticmethod
    def _estimate_center(
        landmarks: dict[str, LandmarkPoint],
    ) -> tuple[float, float] | None:
        torso_pts = [
            landmarks[k]
            for k in CORE_TORSO_LANDMARKS
            if k in landmarks and landmarks[k].visible
        ]
        pts = torso_pts if torso_pts else [p for p in landmarks.values() if p.visible]
        if not pts:
            return None
        cx = float(sum(p.x for p in pts) / len(pts))
        cy = float(sum(p.y for p in pts) / len(pts))
        return cx, cy

    def update(
        self, detected: bool, landmarks: dict[str, LandmarkPoint]
    ) -> TrackingState:
        """Advance tracker one frame and indicate whether smoothers should reset."""
        if not detected:
            if not self._active:
                return TrackingState(
                    track_id=self._track_id,
                    status="IDLE",
                    frames_tracked=0,
                    consecutive_missing_frames=self._missing_count,
                    should_reset_smoother=False,
                    center_of_mass_norm=None,
                    displacement_norm=0.0,
                )

            self._missing_count += 1
            if self._missing_count > self.max_missing_frames:
                expired_id = self._track_id
                self._active = False
                self._frames_tracked = 0
                self._prev_center = None
                return TrackingState(
                    track_id=expired_id,
                    status="LOST_RESET",
                    frames_tracked=0,
                    consecutive_missing_frames=self._missing_count,
                    should_reset_smoother=True,
                    center_of_mass_norm=None,
                    displacement_norm=0.0,
                )

            return TrackingState(
                track_id=self._track_id,
                status="LOST_TEMPORARILY",
                frames_tracked=self._frames_tracked,
                consecutive_missing_frames=self._missing_count,
                should_reset_smoother=False,
                center_of_mass_norm=self._prev_center,
                displacement_norm=0.0,
            )

        center = self._estimate_center(landmarks)
        disp = (
            math.hypot(
                center[0] - self._prev_center[0], center[1] - self._prev_center[1]
            )
            if (center is not None and self._prev_center is not None)
            else 0.0
        )

        if not self._active:
            self._track_id += 1
            self._active = True
            self._frames_tracked = 1
            self._missing_count = 0
            self._prev_center = center
            return TrackingState(
                track_id=self._track_id,
                status="NEW_TRACK",
                frames_tracked=1,
                consecutive_missing_frames=0,
                should_reset_smoother=False,
                center_of_mass_norm=center,
                displacement_norm=0.0,
            )

        was_temporarily_lost = self._missing_count > 0
        self._frames_tracked += 1
        self._missing_count = 0
        self._prev_center = center
        return TrackingState(
            track_id=self._track_id,
            status="REACQUIRED" if was_temporarily_lost else "TRACKING",
            frames_tracked=self._frames_tracked,
            consecutive_missing_frames=0,
            should_reset_smoother=False,
            center_of_mass_norm=center,
            displacement_norm=disp,
        )
