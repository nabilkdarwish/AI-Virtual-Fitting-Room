"""
Cross-module bridges isolating dynamic imports and MediaPipe Tasks adaptation from TryOnEngine.

Provides clean, SRP-compliant adapters connecting Module 04 (`04_Virtual_TryOn`) to:
- Module 01 (`01_Computer_Vision`): Pose estimation, smoothing, human detection, tracking & camera
- Module 02 (`02_Image_Processing`): Letterbox preprocessing, human/clothing segmentation & masks
- Module 03 (`03_AI_Models`): Optional CatVTON diffusion / classical baseline interface
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .garment_alignment import GarmentAlignment
    from .tryon_config import PROJECT_ROOT, TryOnConfig
except ImportError:
    from garment_alignment import GarmentAlignment
    from tryon_config import PROJECT_ROOT, TryOnConfig


_LOADED_SIBLING_CACHE: dict[str, Any] = {}
_LOADER_LOCK = threading.Lock()


def load_sibling_module(folder_name: str, module_name: str) -> Any | None:
    """
    Thread-safe loader for Python modules inside digit-prefixed sibling folders
    (e.g., `01_Computer_Vision`, `02_Image_Processing`, `03_AI_Models`).

    Returns `None` when the file does not exist or is empty (0 bytes).
    """
    cache_key = f"{folder_name}.{module_name}"
    if cache_key in _LOADED_SIBLING_CACHE:
        return _LOADED_SIBLING_CACHE[cache_key]

    with _LOADER_LOCK:
        if cache_key in _LOADED_SIBLING_CACHE:
            return _LOADED_SIBLING_CACHE[cache_key]

        folder_path = (PROJECT_ROOT / folder_name).resolve()
        file_path = folder_path / f"{module_name}.py"
        if not file_path.is_file() or file_path.stat().st_size == 0:
            return None

        folder_str = str(folder_path)
        if folder_str not in sys.path:
            sys.path.insert(0, folder_str)

        spec = importlib.util.spec_from_file_location(f"_vton_{folder_name}_{module_name}", file_path)
        if spec is None or spec.loader is None:
            return None

        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _LOADED_SIBLING_CACHE[cache_key] = mod
        return mod


# Backwards-compatible alias
_load_sibling_module = load_sibling_module


class _MediaPipeTasksPoseAdapter:
    """
    Adapter enabling Youssef's 01_Computer_Vision pose data contract on MediaPipe >= 0.10.30 / 1.x
    using `RunningMode.IMAGE` for static photos and `RunningMode.VIDEO` for live streams.
    """

    def __init__(self, model_path: Path, pose_mod: Any, min_conf: float = 0.5) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._vision = vision
        self._BaseOptions = BaseOptions
        self._model_path = model_path.resolve()
        self._pose_mod = pose_mod
        self._min_conf = float(min_conf)
        self._last_video_ts_ms: int = 0
        self._video_landmarker: Any | None = None

        img_options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self._min_conf,
            min_pose_presence_confidence=self._min_conf,
            min_tracking_confidence=self._min_conf,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(img_options)

    def _ensure_video_landmarker(self) -> Any:
        if self._video_landmarker is None:
            vid_options = self._vision.PoseLandmarkerOptions(
                base_options=self._BaseOptions(model_asset_path=str(self._model_path)),
                running_mode=self._vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self._min_conf,
                min_pose_presence_confidence=self._min_conf,
                min_tracking_confidence=self._min_conf,
            )
            self._video_landmarker = self._vision.PoseLandmarker.create_from_options(vid_options)
        return self._video_landmarker

    def reset_video_state(self) -> None:
        if self._video_landmarker is not None:
            try:
                self._video_landmarker.close()
            except Exception:
                pass
            self._video_landmarker = None
        self._last_video_ts_ms = 0

    def detect(self, rgb_frame: np.ndarray, is_video: bool = False) -> Any:
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame),
        )
        if is_video:
            now_ms = int(time.perf_counter() * 1000.0)
            ts_ms = max(now_ms, self._last_video_ts_ms + 1)
            self._last_video_ts_ms = ts_ms
            res = self._ensure_video_landmarker().detect_for_video(mp_image, ts_ms)
        else:
            res = self._landmarker.detect(mp_image)

        if not res or not res.pose_landmarks:
            return self._pose_mod.PoseDetectionOutput(
                person_detected=False, overall_confidence=0.0, landmarks={}
            )

        raw_lms = res.pose_landmarks[0]
        extracted: dict[str, Any] = {}
        for idx, name in self._pose_mod.MEDIAPIPE_33_LANDMARKS.items():
            if idx >= len(raw_lms):
                continue
            lm = raw_lms[idx]
            raw_x = float(lm.x)
            raw_y = float(lm.y)
            vis = self._pose_mod.clamp01(float(getattr(lm, "visibility", 1.0)))
            pres = self._pose_mod.clamp01(float(getattr(lm, "presence", 1.0)))
            conf = min(vis, pres)

            # Reject off-frame landmarks (e.g., seated hips below bottom edge)
            in_frame = (0.01 <= raw_x <= 0.99) and (0.01 <= raw_y <= 0.97)
            if not in_frame:
                conf = 0.0

            extracted[name] = self._pose_mod.RawLandmark(
                index=idx,
                name=name,
                x=self._pose_mod.clamp01(raw_x),
                y=self._pose_mod.clamp01(raw_y),
                z=float(lm.z),
                confidence=conf,
            )

        shoulder_confs = [
            extracted[k].confidence
            for k in ("left_shoulder", "right_shoulder")
            if k in extracted and extracted[k].confidence > 0.0
        ]
        torso_confs = [
            extracted[k].confidence
            for k in self._pose_mod.CORE_TORSO_LANDMARKS
            if k in extracted and extracted[k].confidence > 0.0
        ]
        if len(shoulder_confs) == 2:
            overall_conf = float(sum(shoulder_confs) / 2.0)
        elif torso_confs:
            overall_conf = float(sum(torso_confs) / len(torso_confs))
        else:
            overall_conf = float(
                sum(p.confidence for p in extracted.values()) / max(1, len(extracted))
            )
        has_visible = any(p.confidence >= self._min_conf for p in extracted.values())
        return self._pose_mod.PoseDetectionOutput(
            person_detected=bool(has_visible and overall_conf >= 0.35),
            overall_confidence=self._pose_mod.clamp01(overall_conf),
            landmarks=extracted,
        )

    def close(self) -> None:
        self.reset_video_state()
        if getattr(self, "_landmarker", None) is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


class CVModuleBridge:
    """Connects directly to Youssef's 01_Computer_Vision classes with graceful version fallback."""

    def __init__(self, config: TryOnConfig) -> None:
        self.config = config
        self.vision_cfg_mod = load_sibling_module("01_Computer_Vision", "vision_config")
        self.pose_mod = load_sibling_module("01_Computer_Vision", "pose_estimation")
        self.human_mod = load_sibling_module("01_Computer_Vision", "human_detection")
        self.tracker_mod = load_sibling_module("01_Computer_Vision", "body_tracking")
        self.smoother_mod = load_sibling_module("01_Computer_Vision", "pose_smoothing")
        self.camera_mod = load_sibling_module("01_Computer_Vision", "camera_manager")

        self.detector: Any | None = None
        self.pose_backend: str = "unavailable"
        self.pose_backend_note: str = "Not initialized"

        self.human_detector = (
            self.human_mod.HumanDetector() if self.human_mod is not None else None
        )
        self.body_tracker = (
            self.tracker_mod.BodyTracker() if self.tracker_mod is not None else None
        )
        self.pose_smoother = (
            self.smoother_mod.PoseSmoother(method="ema", ema_alpha=0.45)
            if self.smoother_mod is not None
            else None
        )
        self._init_pose_detector()

    def _init_pose_detector(self) -> None:
        if self.pose_mod is None or self.vision_cfg_mod is None:
            self.pose_backend = "unavailable"
            self.pose_backend_note = "01_Computer_Vision pose modules not found."
            return

        # 1. Primary path: Youssef's PoseEstimator (mediapipe.solutions.pose)
        try:
            vcfg = self.vision_cfg_mod.VisionConfig(static_image_mode=False)
            self.detector = self.pose_mod.PoseEstimator(config=vcfg)
            self.pose_backend = "01_Computer_Vision:mediapipe_solutions"
            self.pose_backend_note = "Active via 01_Computer_Vision.PoseEstimator (mp.solutions.pose)"
            return
        except Exception as exc:
            primary_err = str(exc)

        # 2. Secondary path: MediaPipe Tasks PoseLandmarker (mediapipe >= 0.10.30 / 1.x)
        task_path = Path(self.config.pose_landmarker_model_path)
        if task_path.is_file():
            try:
                self.detector = _MediaPipeTasksPoseAdapter(task_path, self.pose_mod)
                self.pose_backend = "01_Computer_Vision:mediapipe_tasks"
                self.pose_backend_note = (
                    f"Active via PoseLandmarker Tasks adapter ({task_path.name})"
                )
                return
            except Exception as exc:
                primary_err = f"{primary_err} | Tasks fallback: {exc}"

        # 3. Graceful fallback: derive pose from 02_Image_Processing silhouette
        self.detector = None
        self.pose_backend = "02_Image_Processing:silhouette_fallback"
        self.pose_backend_note = (
            f"PoseEstimator unavailable ({primary_err}); using 02_Image_Processing fallback."
        )

    def reset_temporal_state(self) -> None:
        if self.body_tracker is not None:
            self.body_tracker.reset()
        if self.pose_smoother is not None:
            self.pose_smoother.reset()
        if hasattr(self.detector, "reset_video_state"):
            self.detector.reset_video_state()

    def estimate_pose(
        self,
        rgb_frame: np.ndarray,
        smooth: bool = True,
    ) -> tuple[dict[str, Any], str, str, str]:
        """Run pose detection, temporal smoothing, human verification, and body tracking."""
        h, w = rgb_frame.shape[:2]
        if self.detector is None or self.pose_mod is None:
            return {}, self.pose_backend, "POSE_FALLBACK", "IDLE"

        if isinstance(self.detector, _MediaPipeTasksPoseAdapter):
            raw_out = self.detector.detect(rgb_frame, is_video=smooth)
        else:
            raw_out = self.detector.detect(rgb_frame)

        if not raw_out.person_detected or not raw_out.landmarks:
            if self.body_tracker is not None:
                tr = self.body_tracker.update(False, {})
                if tr.should_reset_smoother and self.pose_smoother is not None:
                    self.pose_smoother.reset()
                return {}, self.pose_backend, "NO_PERSON_DETECTED", tr.status
            return {}, self.pose_backend, "NO_PERSON_DETECTED", "IDLE"

        min_vis = 0.50
        coords = {
            name: (lm.x, lm.y, lm.z)
            for name, lm in raw_out.landmarks.items()
            if lm.confidence >= min_vis
        }
        did_smooth = False
        if smooth and self.pose_smoother is not None:
            coords, did_smooth = self.pose_smoother.smooth(
                coords, timestamp_ms=time.perf_counter() * 1000.0
            )

        landmarks: dict[str, Any] = {}
        for name, raw_lm in raw_out.landmarks.items():
            sx, sy, sz = coords.get(name, (raw_lm.x, raw_lm.y, raw_lm.z))
            px, py = self.pose_mod.normalized_to_pixel(sx, sy, w, h)
            landmarks[name] = self.pose_mod.LandmarkPoint(
                name=name,
                x=float(sx),
                y=float(sy),
                z=float(sz),
                pixel_x=px,
                pixel_y=py,
                confidence=float(raw_lm.confidence),
                visible=bool(raw_lm.confidence >= min_vis),
                smoothed=did_smooth,
                index=raw_lm.index,
            )

        det_status = "OK"
        detected_flag = True
        if self.human_detector is not None:
            det_res = self.human_detector.detect_human(
                person_detected_flag=True,
                overall_confidence=raw_out.overall_confidence,
                landmarks=landmarks,
                frame_width=w,
                frame_height=h,
            )
            det_status = det_res.status_code
            detected_flag = det_res.detected

        track_status = "TRACKING"
        if self.body_tracker is not None:
            tr_res = self.body_tracker.update(detected_flag, landmarks)
            track_status = tr_res.status
            if tr_res.should_reset_smoother and self.pose_smoother is not None:
                self.pose_smoother.reset()

        torso = self.pose_mod.compute_torso_metrics(landmarks, w, h)
        if torso is not None:
            landmarks.update(self.pose_mod.compute_derived_anchors(landmarks, torso))

        return landmarks, self.pose_backend, det_status, track_status

    def close(self) -> None:
        if self.detector is not None:
            try:
                self.detector.close()
            except Exception:
                pass
            self.detector = None


class ImageProcessingBridge:
    """Connects directly to Mohamed Metwally's 02_Image_Processing pipeline."""

    def __init__(self, config: TryOnConfig) -> None:
        self.config = config
        self.cfg_mod = load_sibling_module("02_Image_Processing", "image_processing_config")
        self.mask_mod = load_sibling_module("02_Image_Processing", "mask_generation")
        self.pipeline: Any | None = None
        self.available: bool = False
        self.note: str = "Not loaded"

        if self.cfg_mod is not None and self.mask_mod is not None:
            ip_cfg = self.cfg_mod.ImageProcessingConfig(
                target_width=config.processing_width,
                target_height=config.processing_height,
            )
            self.pipeline = self.mask_mod.ImageProcessingPipeline(config=ip_cfg)
            self.available = True
            self.note = "Active via 02_Image_Processing.ImageProcessingPipeline"
        else:
            self.note = "02_Image_Processing modules not found."

    def process(
        self,
        rgb_frame: np.ndarray,
        landmarks: dict[str, Any] | None = None,
        keypoints_normalized: bool = False,
        segmentation_method: str | None = None,
    ) -> dict[str, Any] | None:
        if not self.available or self.pipeline is None:
            return None
        return self.pipeline.process_frame(
            rgb_frame,
            keypoints_dict=landmarks,
            keypoints_normalized=keypoints_normalized,
            segmentation_method=segmentation_method or self.config.segmentation_method,
        )

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.close()
            except Exception:
                pass
            self.pipeline = None
        self.available = False


class AIModelBridge:
    """Pluggable bridge for Mohamed Alaa's 03_AI_Models module."""

    def __init__(self) -> None:
        self.interface_mod = load_sibling_module("03_AI_Models", "model_interface")
        self._callable: Any | None = None
        self.available: bool = False
        self.note: str = "Pending Mohamed Alaa (03_AI_Models/model_interface.py is empty)."

        if self.interface_mod is None:
            return

        if callable(getattr(self.interface_mod, "run_tryon", None)):
            self._callable = self.interface_mod.run_tryon
            self.available = True
            self.note = "Active via 03_AI_Models.model_interface.run_tryon"
            return

        for cls_name in ("VTONModelInterface", "ModelInterface", "VirtualTryOnModel"):
            cls = getattr(self.interface_mod, cls_name, None)
            if cls is not None:
                try:
                    instance = cls()
                    for method_name in ("infer", "predict", "generate", "run"):
                        if callable(getattr(instance, method_name, None)):
                            self._callable = getattr(instance, method_name)
                            self.available = True
                            self.note = f"Active via 03_AI_Models.{cls_name}.{method_name}"
                            return
                except Exception as exc:
                    self.note = f"03_AI_Models.{cls_name} found but failed to initialize: {exc}"
                    return

        self.note = "03_AI_Models/model_interface.py loaded, awaiting run_tryon or ModelInterface."

    def infer(
        self,
        agnostic_image: np.ndarray,
        garment_rgb: np.ndarray,
        agnostic_mask: np.ndarray,
        person_rgb: np.ndarray,
    ) -> np.ndarray | None:
        if not self.available or self._callable is None:
            return None
        try:
            out = self._callable(
                agnostic_image=agnostic_image,
                garment_image=garment_rgb,
                agnostic_mask=agnostic_mask,
                person_image=person_rgb,
            )
            if isinstance(out, np.ndarray) and out.ndim == 3 and out.shape[2] == 3:
                return np.clip(out, 0, 255).astype(np.uint8)
        except Exception:
            return None
        return None


def draw_pose_overlay(
    rgb_frame: np.ndarray,
    keypoints_px: dict[str, tuple[float, float]] | dict[str, Any],
    alignment: GarmentAlignment | None = None,
    transform_info: dict[str, Any] | None = None,
) -> np.ndarray:
    """Draw detected keypoints and aligned garment target quad cropped to natural aspect ratio."""
    vis = rgb_frame.copy()
    h, w = vis.shape[:2]

    if alignment is not None and alignment.valid and alignment.target_quad is not None:
        quad = np.round(alignment.target_quad).astype(np.int32)
        cv2.polylines(vis, [quad], isClosed=True, color=(56, 189, 248), thickness=2, lineType=cv2.LINE_AA)

    pts: dict[str, tuple[int, int]] = {}
    for name, val in (keypoints_px or {}).items():
        if hasattr(val, "pixel_x") and hasattr(val, "pixel_y"):
            if getattr(val, "visible", True):
                pts[name] = (int(val.pixel_x), int(val.pixel_y))
        elif isinstance(val, (tuple, list)) and len(val) >= 2:
            pts[name] = (int(round(float(val[0]))), int(round(float(val[1]))))

    links = (
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
    )
    for a, b in links:
        if a in pts and b in pts:
            cv2.line(vis, pts[a], pts[b], (34, 197, 94), 2, cv2.LINE_AA)

    key_body_points = {
        "nose",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
    }
    for name, (px, py) in pts.items():
        if name not in key_body_points:
            continue
        if 0 <= px < w and 0 <= py < h:
            if "shoulder" in name or "hip" in name:
                color, radius = (244, 63, 94), 5
            else:
                color, radius = (250, 204, 21), 4
            cv2.circle(vis, (px, py), radius, color, -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), radius + 1, (255, 255, 255), 1, cv2.LINE_AA)

    if transform_info:
        pad_l = max(0, min(w - 1, int(transform_info.get("pad_left", 0))))
        pad_t = max(0, min(h - 1, int(transform_info.get("pad_top", 0))))
        rw = transform_info.get("resized_width", transform_info.get("new_width"))
        rh = transform_info.get("resized_height", transform_info.get("new_height"))
        if rw is not None and rh is not None:
            new_w = max(1, min(w - pad_l, int(rw)))
            new_h = max(1, min(h - pad_t, int(rh)))
            vis = np.ascontiguousarray(vis[pad_t : pad_t + new_h, pad_l : pad_l + new_w])

    return vis


# Backwards-compatible aliases
_CVModuleBridge = CVModuleBridge
_ImageProcessingBridge = ImageProcessingBridge
_AIModelBridge = AIModelBridge
_draw_pose_overlay = draw_pose_overlay
