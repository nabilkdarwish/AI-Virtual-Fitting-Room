"""Main CV frame orchestrator (`frame_processor.py`): Mirror, RGB, Pose, Tracking & Smoothing."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from .body_tracking import BodyTracker, TrackingState
    from .camera_manager import CameraManager
    from .human_detection import HumanDetectionResult, HumanDetector
    from .pose_estimation import (
        BasePoseDetector,
        LandmarkPoint,
        PoseEstimator,
        TorsoMetrics,
        compute_derived_anchors,
        compute_torso_metrics,
        normalized_to_pixel,
    )
    from .pose_smoothing import PoseSmoother
    from .vision_config import VisionConfig, load_vision_config
except ImportError:
    from body_tracking import BodyTracker, TrackingState
    from camera_manager import CameraManager
    from human_detection import HumanDetectionResult, HumanDetector
    from pose_estimation import (
        BasePoseDetector,
        LandmarkPoint,
        PoseEstimator,
        TorsoMetrics,
        compute_derived_anchors,
        compute_torso_metrics,
        normalized_to_pixel,
    )
    from pose_smoothing import PoseSmoother
    from vision_config import VisionConfig, load_vision_config


def flip_frame_horizontally(frame: np.ndarray) -> np.ndarray:
    """Flip an image horizontally (mirror effect) using cv2.flip or NumPy."""
    if frame is None or frame.ndim < 2:
        raise ValueError("Expected a valid image array to flip.")
    try:
        import cv2

        return np.ascontiguousarray(cv2.flip(frame, 1))
    except ImportError:
        return np.ascontiguousarray(frame[:, ::-1])


def bgr_to_rgb(bgr_frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame to RGB for MediaPipe, AI models, and Streamlit."""
    if bgr_frame is None or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError("Expected a valid (H, W, 3) BGR image.")
    try:
        import cv2

        return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    except ImportError:
        return np.ascontiguousarray(bgr_frame[:, :, ::-1])


@dataclass
class FrameResult:
    """
    Complete output emitted per frame by `FrameProcessor`.

    Key teammate fields matching `01_Computer_Vision/README.md`:
    - `frame`: Mirrored RGB frame (`np.ndarray`, uint8, shape `(H, W, 3)`)
    - `keypoints_dict`: Structured dictionary of all 33 pose landmarks + derived
      `shoulders`, `chest`, `waist`, `hips`, `elbows`, `wrists`, `torso_metrics`,
      `human_detection`, and `tracking`.
    """

    frame_index: int
    timestamp_ms: float
    frame_width: int
    frame_height: int
    mirrored: bool
    person_detected: bool
    overall_confidence: float
    status_message: str
    fps: float = 0.0
    landmarks: dict[str, LandmarkPoint] = field(default_factory=dict)
    derived_anchors: dict[str, LandmarkPoint] = field(default_factory=dict)
    torso_metrics: TorsoMetrics | None = None
    human_detection: HumanDetectionResult | None = None
    tracking: TrackingState | None = None
    keypoints_dict: dict[str, Any] = field(default_factory=dict)
    frame: np.ndarray | None = field(default=None, repr=False)  # Mirrored RGB frame
    mirrored_bgr_frame: np.ndarray | None = field(default=None, repr=False)
    annotated_bgr_frame: np.ndarray | None = field(default=None, repr=False)
    original_bgr_frame: np.ndarray | None = field(default=None, repr=False)

    def to_handoff_tuple(self) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Return `(frame, keypoints_dict)` matching the GitHub repo output contract."""
        return self.frame, self.keypoints_dict

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": int(self.frame_index),
            "timestamp_ms": round(float(self.timestamp_ms), 2),
            "image_size": {
                "width": int(self.frame_width),
                "height": int(self.frame_height),
            },
            "color_space": "RGB" if self.frame is not None else "BGR",
            "mirrored": bool(self.mirrored),
            "person_detected": bool(self.person_detected),
            "overall_confidence": round(float(self.overall_confidence), 4),
            "status_message": self.status_message,
            "fps": round(float(self.fps), 2),
            "keypoints_dict": self.keypoints_dict,
        }

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _build_keypoints_dict(
    person_detected: bool,
    overall_confidence: float,
    landmarks: dict[str, LandmarkPoint],
    derived_anchors: dict[str, LandmarkPoint],
    torso_metrics: TorsoMetrics | None,
    human_detection: HumanDetectionResult,
    tracking: TrackingState,
) -> dict[str, Any]:
    all_lms = {k: v.to_dict() for k, v in landmarks.items()}
    anchors = {k: v.to_dict() for k, v in derived_anchors.items()}

    return {
        "person_detected": bool(person_detected),
        "overall_confidence": round(float(overall_confidence), 4),
        "human_detection": human_detection.to_dict(),
        "tracking": tracking.to_dict(),
        "torso_metrics": torso_metrics.to_dict() if torso_metrics is not None else None,
        "shoulders": {
            "left": all_lms.get("left_shoulder"),
            "right": all_lms.get("right_shoulder"),
            "center": anchors.get("shoulder_center"),
        },
        "chest": anchors.get("chest"),
        "waist": anchors.get("waist"),
        "hips": {
            "left": all_lms.get("left_hip"),
            "right": all_lms.get("right_hip"),
            "center": anchors.get("hip_center"),
        },
        "elbows": {
            "left": all_lms.get("left_elbow"),
            "right": all_lms.get("right_elbow"),
        },
        "wrists": {
            "left": all_lms.get("left_wrist"),
            "right": all_lms.get("right_wrist"),
        },
        "derived_anchors": anchors,
        "landmarks_33": all_lms,
    }


class FrameProcessor:
    """
    Central Computer Vision orchestrator connecting CameraManager, Mirror/RGB conversion,
    PoseEstimator (33 MediaPipe keypoints), HumanDetector, BodyTracker, and PoseSmoother.
    """

    def __init__(
        self,
        config: VisionConfig | None = None,
        camera: CameraManager | None = None,
        detector: BasePoseDetector | None = None,
        renderer: Any | None = None,
    ) -> None:
        self.config = (config or load_vision_config()).validate()
        self.camera = camera
        self.detector: BasePoseDetector = detector or PoseEstimator(self.config)
        self.human_detector = HumanDetector(
            bbox_padding_norm=self.config.bbox_padding_norm,
            min_visible_points=self.config.min_visible_points_for_person,
        )
        self.tracker = BodyTracker(max_missing_frames=self.config.max_missing_frames)
        self.smoother = PoseSmoother(
            method=self.config.smoothing_method,
            window_size=self.config.smoothing_window,
            ema_alpha=self.config.ema_alpha,
            one_euro_min_cutoff=self.config.one_euro_min_cutoff,
            one_euro_beta=self.config.one_euro_beta,
            one_euro_d_cutoff=self.config.one_euro_d_cutoff,
            max_missing_frames=self.config.max_missing_frames,
        )
        if renderer is None:
            MirrorOverlayRenderer = None
            try:
                from .renderer import MirrorOverlayRenderer
            except ImportError:
                try:
                    from renderer import MirrorOverlayRenderer
                except ImportError:
                    MirrorOverlayRenderer = None

            if MirrorOverlayRenderer is not None:
                self.renderer = MirrorOverlayRenderer(
                    show_landmarks=self.config.show_landmarks,
                    show_skeleton=self.config.show_skeleton,
                    show_bbox=self.config.show_bbox,
                    show_hud=self.config.show_hud,
                )
            else:
                self.renderer = None
        else:
            self.renderer = renderer

        self._frame_index = 0
        self._last_time_s: float | None = None
        self._smoothed_fps = 0.0
        self._closed = False

    def _smoother_label(self) -> str:
        if self.smoother.method == "none":
            return "none"
        if self.smoother.method == "moving_average":
            return f"ma(w={self.smoother.window_size})"
        if self.smoother.method == "ema":
            return f"ema(a={self.smoother.ema_alpha:.2f})"
        return "one_euro"

    def set_mirror(self, enabled: bool) -> None:
        self.config.mirror_flip = bool(enabled)

    def set_show_landmarks(self, enabled: bool) -> None:
        self.config.show_landmarks = bool(enabled)
        if hasattr(self.renderer, "show_landmarks"):
            self.renderer.show_landmarks = bool(enabled)

    def process_frame(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: float | None = None,
    ) -> FrameResult:
        """
        Process one captured BGR frame through:
        Mirror Flip -> BGR-to-RGB -> 33-point Pose Estimation -> Smoothing -> Human & Track Update.
        """
        if bgr_frame is None or bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
            raise ValueError("Expected a valid (H, W, 3) BGR image.")

        now_s = time.perf_counter()
        if timestamp_ms is None:
            timestamp_ms = now_s * 1000.0

        if self._last_time_s is not None:
            dt = max(now_s - self._last_time_s, 1e-4)
            inst_fps = 1.0 / dt
            self._smoothed_fps = (
                inst_fps
                if self._smoothed_fps == 0.0
                else (0.2 * inst_fps + 0.8 * self._smoothed_fps)
            )
        self._last_time_s = now_s

        original_bgr = bgr_frame if self.config.include_original_frame else None
        mirrored_bgr = (
            flip_frame_horizontally(bgr_frame)
            if self.config.mirror_flip
            else np.ascontiguousarray(bgr_frame)
        )
        mirrored_rgb = bgr_to_rgb(mirrored_bgr)
        active_handoff_frame = (
            mirrored_rgb if self.config.convert_to_rgb else mirrored_bgr
        )

        height, width = mirrored_bgr.shape[:2]
        det = self.detector.detect(mirrored_rgb)

        landmarks_out: dict[str, LandmarkPoint] = {}
        if det.person_detected and det.landmarks:
            min_vis = self.config.min_visibility_threshold
            visible_coords = {
                name: (lm.x, lm.y, lm.z)
                for name, lm in det.landmarks.items()
                if lm.confidence >= min_vis
            }

            if visible_coords:
                smoothed_coords, did_smooth = self.smoother.smooth(
                    visible_coords, timestamp_ms=timestamp_ms
                )
            else:
                self.smoother.mark_missing(set())
                smoothed_coords, did_smooth = {}, False

            for name, lm in det.landmarks.items():
                is_vis = lm.confidence >= min_vis
                if name in smoothed_coords:
                    nx, ny, nz = smoothed_coords[name]
                    was_smoothed = did_smooth
                else:
                    nx, ny, nz = lm.x, lm.y, lm.z
                    was_smoothed = False

                px, py = normalized_to_pixel(nx, ny, width, height)
                landmarks_out[name] = LandmarkPoint(
                    index=lm.index,
                    name=name,
                    x=nx,
                    y=ny,
                    z=nz,
                    pixel_x=px,
                    pixel_y=py,
                    confidence=lm.confidence,
                    visible=is_vis,
                    smoothed=was_smoothed,
                )
        else:
            self.smoother.mark_missing(set())

        human_det = self.human_detector.detect_human(
            person_detected_flag=det.person_detected,
            overall_confidence=det.overall_confidence,
            landmarks=landmarks_out,
            frame_width=width,
            frame_height=height,
        )
        track_state = self.tracker.update(human_det.detected, landmarks_out)
        if track_state.should_reset_smoother:
            self.smoother.reset()

        torso_metrics = (
            compute_torso_metrics(landmarks_out, width, height)
            if human_det.detected
            else None
        )
        derived_anchors = (
            compute_derived_anchors(landmarks_out, torso_metrics)
            if human_det.detected
            else {}
        )

        if not human_det.detected:
            status_message = "No person detected in camera view."
        elif not human_det.torso_visible:
            status_message = "Person detected, torso partially out of frame."
        else:
            status_message = "Person detected and tracked."

        kp_dict = _build_keypoints_dict(
            person_detected=human_det.detected,
            overall_confidence=human_det.confidence if human_det.detected else 0.0,
            landmarks=landmarks_out,
            derived_anchors=derived_anchors,
            torso_metrics=torso_metrics,
            human_detection=human_det,
            tracking=track_state,
        )

        result = FrameResult(
            frame_index=self._frame_index,
            timestamp_ms=float(timestamp_ms),
            frame_width=width,
            frame_height=height,
            mirrored=bool(self.config.mirror_flip),
            person_detected=human_det.detected,
            overall_confidence=human_det.confidence if human_det.detected else 0.0,
            status_message=status_message,
            fps=self._smoothed_fps,
            landmarks=landmarks_out,
            derived_anchors=derived_anchors,
            torso_metrics=torso_metrics,
            human_detection=human_det,
            tracking=track_state,
            keypoints_dict=kp_dict,
            frame=active_handoff_frame,
            mirrored_bgr_frame=mirrored_bgr,
            original_bgr_frame=original_bgr,
        )
        if self.renderer is not None:
            result.annotated_bgr_frame = self.renderer.render(
                mirrored_bgr,
                result,
                smoother_label=self._smoother_label(),
            )
        else:
            result.annotated_bgr_frame = mirrored_bgr.copy()
        self._frame_index += 1
        return result

    def iter_frames(self, max_frames: int | None = None) -> Iterator[FrameResult]:
        """Yield `FrameResult` objects continuously from laptop webcam or video file."""
        own_camera = False
        if self.camera is None:
            self.camera = CameraManager(config=self.config)
            own_camera = True

        self.camera.open()
        yielded = 0
        try:
            while max_frames is None or yielded < max_frames:
                ok, raw_bgr = self.camera.read_frame()
                if not ok or raw_bgr is None:
                    if (
                        self.camera.is_video_file
                        or self.camera.should_abort_on_failures()
                    ):
                        break
                    continue
                yield self.process_frame(raw_bgr)
                yielded += 1
        finally:
            if own_camera and self.camera is not None:
                self.camera.release()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.camera is not None:
                self.camera.release()
        finally:
            self.detector.close()

    def __enter__(self) -> FrameProcessor:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
