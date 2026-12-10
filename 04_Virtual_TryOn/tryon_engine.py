"""Central Virtual Try-On engine integrating Modules 01 (CV), 02 (Image Processing), 03 (AI), and 04."""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from .compositor import CompositeResult, GarmentCompositor, restore_to_original_frame
    from .garment_alignment import GarmentAligner, GarmentAlignment
    from .garment_loader import GarmentLoader, LoadedGarment
    from .garment_warping import GarmentWarper, WarpedGarment
    from .neural_refiner import NeuralTryOnRefiner
    from .rendering import GarmentRenderer, RenderedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig
except ImportError:
    from compositor import CompositeResult, GarmentCompositor, restore_to_original_frame
    from garment_alignment import GarmentAligner, GarmentAlignment
    from garment_loader import GarmentLoader, LoadedGarment
    from garment_warping import GarmentWarper, WarpedGarment
    from neural_refiner import NeuralTryOnRefiner
    from rendering import GarmentRenderer, RenderedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig


_LOADED_SIBLING_CACHE: dict[str, Any] = {}


def _load_sibling_module(folder_name: str, module_name: str) -> Any | None:
    """
    Safely import a Python module from a digit-prefixed sibling folder (e.g., `01_Computer_Vision`).

    Returns `None` if the file does not exist or is currently empty (0 bytes).
    """
    cache_key = f"{folder_name}.{module_name}"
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
    # Register under the module's short name only if not already loaded from another package
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _LOADED_SIBLING_CACHE[cache_key] = mod
    return mod


@dataclass
class TryOnResult:
    """Complete output of one Virtual Try-On execution step."""

    final_frame: np.ndarray  # (H, W, 3) uint8 RGB
    success: bool
    status_message: str
    mode_used: str  # "fast_warp_tps", "fast_warp_perspective", "fast_warp_affine", "ai_enhanced", "passthrough"
    pose_source: str
    segmentation_method: str
    tracking_status: str = "IDLE"
    detection_status: str = "UNKNOWN"
    alignment_status: str = "UNKNOWN"
    timings_ms: dict[str, float] = field(default_factory=dict)
    landmarks: dict[str, Any] = field(default_factory=dict)
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def fps(self) -> float:
        total = float(self.timings_ms.get("total_ms", 0.0))
        return round(1000.0 / total, 2) if total > 0.0 else 0.0


class _MediaPipeTasksPoseAdapter:
    """
    Adapter enabling Youssef's 01_Computer_Vision pose data contract on MediaPipe >= 0.10.30 / 1.x
    where `mp.solutions.pose` was replaced by `mediapipe.tasks.python.vision.PoseLandmarker`.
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

            # Critical close-up laptop webcam guard: landmarks outside the camera frame
            # (e.g. hips below the bottom edge when seated) must NOT be clamped to y=1.0
            # as visible points, otherwise torso height collapses vertically.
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
        if getattr(self, "_video_landmarker", None) is not None:
            try:
                self._video_landmarker.close()
            except Exception:
                pass
            self._video_landmarker = None
        if getattr(self, "_landmarker", None) is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


class _CVModuleBridge:
    """Connects directly to Youssef's 01_Computer_Vision classes with graceful version fallback."""

    def __init__(self, config: TryOnConfig) -> None:
        self.config = config
        self.vision_cfg_mod = _load_sibling_module("01_Computer_Vision", "vision_config")
        self.pose_mod = _load_sibling_module("01_Computer_Vision", "pose_estimation")
        self.human_mod = _load_sibling_module("01_Computer_Vision", "human_detection")
        self.tracker_mod = _load_sibling_module("01_Computer_Vision", "body_tracking")
        self.smoother_mod = _load_sibling_module("01_Computer_Vision", "pose_smoothing")
        self.camera_mod = _load_sibling_module("01_Computer_Vision", "camera_manager")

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

        # 2. Secondary path: MediaPipe Tasks PoseLandmarker (for mediapipe >= 0.10.30 / 1.x)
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

        # 3. Graceful fallback: will derive pose from 02_Image_Processing silhouette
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
        """
        Run pose detection, temporal smoothing, human verification, and body tracking.

        Returns `(landmarks_dict, pose_source, detection_status, tracking_status)`.
        """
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

        # Enrich with Youssef's derived torso anchors (chest, waist, shoulder_center, hip_center)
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


class _ImageProcessingBridge:
    """Connects directly to Mohamed Metwally's 02_Image_Processing pipeline."""

    def __init__(self, config: TryOnConfig) -> None:
        self.config = config
        self.cfg_mod = _load_sibling_module("02_Image_Processing", "image_processing_config")
        self.mask_mod = _load_sibling_module("02_Image_Processing", "mask_generation")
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


class _AIModelBridge:
    """
    Clean pluggable hook for Mohamed Alaa's 03_AI_Models module.

    Automatically detects when `03_AI_Models/model_interface.py` is implemented and
    exposes either a `run_tryon(...)` function or a `VTONModelInterface` / `ModelInterface` class.
    """

    def __init__(self) -> None:
        self.interface_mod = _load_sibling_module("03_AI_Models", "model_interface")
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


def _draw_pose_overlay(
    rgb_frame: np.ndarray,
    keypoints_px: dict[str, tuple[float, float]] | dict[str, Any],
    alignment: GarmentAlignment | None = None,
    transform_info: dict[str, Any] | None = None,
) -> np.ndarray:
    """Draw detected keypoints and aligned garment target quad for UI diagnostics & paper figures."""
    vis = rgb_frame.copy()
    h, w = vis.shape[:2]

    # Draw aligned target quad (garment placement region)
    if alignment is not None and alignment.valid and alignment.target_quad is not None:
        quad = np.round(alignment.target_quad).astype(np.int32)
        cv2.polylines(vis, [quad], isClosed=True, color=(56, 189, 248), thickness=2, lineType=cv2.LINE_AA)

    # Draw torso skeleton links if available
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

    # Draw clean body landmarks (prioritize torso/arm landmarks to keep face uncluttered)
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

    # Crop away black letterbox padding so the overlay matches the natural camera aspect ratio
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


def _ensure_rgb_uint8(
    frame: np.ndarray | Image.Image,
    max_side: int | None = 1920,
) -> np.ndarray:
    if isinstance(frame, Image.Image):
        rgb = np.array(ImageOps.exif_transpose(frame).convert("RGB"), dtype=np.uint8)
    elif isinstance(frame, np.ndarray):
        if frame.ndim == 2:
            rgb = np.stack([frame, frame, frame], axis=-1)
        elif frame.ndim == 3 and frame.shape[2] in (3, 4):
            rgb = frame[:, :, :3]
        else:
            raise ValueError(
                f"Expected frame shape (H, W), (H, W, 3), or (H, W, 4), got {frame.shape}"
            )
        rgb = np.clip(rgb, 0, 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb
    else:
        raise TypeError(f"Expected frame as numpy.ndarray or PIL.Image, got {type(frame).__name__}")

    if max_side is not None and max(rgb.shape[0], rgb.shape[1]) > max_side:
        h, w = rgb.shape[:2]
        scale = float(max_side) / float(max(h, w))
        rgb = cv2.resize(
            rgb,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(rgb)


class TryOnEngine:
    """
    End-to-end Virtual Try-On orchestrator connecting:
    - Module 01 (`01_Computer_Vision`): Laptop camera, pose estimation, smoothing & tracking
    - Module 02 (`02_Image_Processing`): Preprocessing, person/clothing segmentation & preserve masks
    - Module 03 (`03_AI_Models`): Optional generative VTON inference hook (when implemented)
    - Module 04 (`04_Virtual_TryOn`): Garment loading, alignment, TPS/perspective/affine warping,
                                      photometric rendering, and occlusion-aware compositing
    - Module 05 (`05_Frontend_Backend`): Clean API consumed by Nour's Streamlit / FastAPI interface
    """

    def __init__(self, config: TryOnConfig | None = None) -> None:
        self.config = (config or TryOnConfig()).validate()
        self._lock = threading.RLock()
        self._last_was_live: bool = False
        self.garment_loader = GarmentLoader(config=self.config)
        self.garment_aligner = GarmentAligner(config=self.config)
        self.garment_warper = GarmentWarper(config=self.config)
        self.garment_renderer = GarmentRenderer(config=self.config)
        self.garment_compositor = GarmentCompositor(config=self.config)

        self.cv_bridge = _CVModuleBridge(config=self.config)
        self.ip_bridge = _ImageProcessingBridge(config=self.config)
        self.ai_bridge = _AIModelBridge()
        self.neural_refiner = NeuralTryOnRefiner(
            checkpoint_path=self.config.neural_checkpoint_path
        )

    def update_config(self, **kwargs: Any) -> TryOnConfig:
        """Atomically validate and apply runtime parameter updates (rolls back on invalid values)."""
        with self._lock:
            candidate_dict = asdict(self.config)
            for key, value in kwargs.items():
                if key not in candidate_dict:
                    raise KeyError(f"Unknown TryOnConfig field: '{key}'")
                candidate_dict[key] = value
            validated = TryOnConfig(**candidate_dict).validate()
            for key in kwargs:
                setattr(self.config, key, getattr(validated, key))
            return self.config

    def reset_session(self) -> None:
        """Reset all temporal smoothers and body tracking state between sessions/photos."""
        with self._lock:
            self.cv_bridge.reset_temporal_state()
            self.garment_aligner.reset()
            self._last_was_live = False

    def get_module_status(self) -> dict[str, dict[str, Any]]:
        """Report live integration readiness of all project modules."""
        return {
            "01_Computer_Vision": {
                "owner": "Youssef",
                "connected": self.cv_bridge.pose_mod is not None,
                "pose_backend": self.cv_bridge.pose_backend,
                "note": self.cv_bridge.pose_backend_note,
            },
            "02_Image_Processing": {
                "owner": "Mohamed Metwally",
                "connected": self.ip_bridge.available,
                "note": self.ip_bridge.note,
            },
            "03_AI_Models": {
                "owner": "Mohamed Alaa",
                "connected": self.ai_bridge.available,
                "note": self.ai_bridge.note,
            },
            "04_Virtual_TryOn": {
                "owner": "Nabil",
                "connected": True,
                "warping_method": self.config.warping_method,
                "blend_mode": self.config.blend_mode,
                "neural_refiner": self.neural_refiner.available,
                "note": (
                    f"Active (TPS/Perspective/Affine + Photometric + Neural Refiner: "
                    f"{self.neural_refiner.note})"
                ),
            },
        }

    def preview_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        mirror_flip: bool | None = None,
        draw_pose: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, str]:
        """
        Return mirrored RGB webcam frame (plus optional live pose overlay) even when no garment
        is selected yet, so Live Mirror always opens immediately.
        """
        with self._lock:
            do_flip = self.config.mirror_webcam_frames if mirror_flip is None else bool(mirror_flip)
            working = cv2.flip(frame_bgr, 1) if do_flip else frame_bgr
            rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
            if not draw_pose:
                return rgb, None, "PREVIEW"
            lms, _, det_status, _ = self.cv_bridge.estimate_pose(rgb, smooth=True)
            overlay = _draw_pose_overlay(rgb, lms, alignment=None, transform_info=None)
            return rgb, overlay, det_status

    def open_laptop_camera(
        self,
        camera_index: int = 0,
        frame_width: int = 1280,
        frame_height: int = 720,
        target_fps: int = 30,
    ) -> Any:
        """Open the laptop webcam via Youssef's `01_Computer_Vision.CameraManager`."""
        if self.cv_bridge.camera_mod is None or self.cv_bridge.vision_cfg_mod is None:
            raise RuntimeError("01_Computer_Vision.CameraManager is not available.")
        vcfg = self.cv_bridge.vision_cfg_mod.VisionConfig(
            camera_index=camera_index,
            frame_width=frame_width,
            frame_height=frame_height,
            target_fps=target_fps,
            mirror_flip=self.config.mirror_webcam_frames,
        )
        return self.cv_bridge.camera_mod.CameraManager(config=vcfg).open()

    def process_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        garment: str | Path | Image.Image | np.ndarray | LoadedGarment,
        clothing_type: str = "Tops",
        mirror_flip: bool | None = None,
        is_live_video: bool = True,
        return_intermediates: bool = False,
        config: TryOnConfig | None = None,
        segmentation_method: str | None = None,
    ) -> TryOnResult:
        """Convenience entrypoint for raw OpenCV BGR webcam frames (flips + converts to RGB)."""
        active_cfg = config.validate() if config is not None else self.config
        do_flip = active_cfg.mirror_webcam_frames if mirror_flip is None else bool(mirror_flip)
        working = cv2.flip(frame_bgr, 1) if do_flip else frame_bgr
        rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
        return self.process_frame(
            frame=rgb,
            garment=garment,
            clothing_type=clothing_type,
            is_live_video=is_live_video,
            return_intermediates=return_intermediates,
            config=active_cfg,
            segmentation_method=segmentation_method,
        )

    def process_frame(
        self,
        frame: np.ndarray | Image.Image,
        garment: str | Path | Image.Image | np.ndarray | LoadedGarment,
        clothing_type: str = "Tops",
        external_landmarks: dict[str, Any] | None = None,
        landmarks_normalized: bool = False,
        mode: str | None = None,
        warping_method: str | None = None,
        is_live_video: bool = False,
        return_intermediates: bool = False,
        config: TryOnConfig | None = None,
        segmentation_method: str | None = None,
    ) -> TryOnResult:
        """
        Execute the full Virtual Try-On pipeline on an RGB frame and target garment.

        Thread-safe via internal RLock and supports isolated per-call `config` overrides
        so multiple Streamlit tabs / sessions can share one cached engine safely.
        """
        with self._lock:
            t_total = time.perf_counter()
            timings: dict[str, float] = {}
            intermediates: dict[str, np.ndarray] = {}

            active_cfg = config.validate() if config is not None else self.config
            # Prevent temporal live-video state from leaking into static photo runs and vice versa
            if is_live_video != self._last_was_live:
                self.cv_bridge.reset_temporal_state()
                self.garment_aligner.reset()
                self._last_was_live = bool(is_live_video)

            original_rgb = _ensure_rgb_uint8(frame)
            active_mode = (mode or active_cfg.engine_mode).lower()
            active_warp = (warping_method or active_cfg.warping_method).lower()
            active_seg = segmentation_method or active_cfg.segmentation_method

            # 1. Load & segment garment
            t0 = time.perf_counter()
            loaded_garment = self.garment_loader.load(
                garment, clothing_type=clothing_type, config=active_cfg
            )
            timings["garment_load_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if return_intermediates:
                intermediates["garment_cutout"] = loaded_garment.rgba

            # 2. Pose estimation (Module 01)
            t0 = time.perf_counter()
            if external_landmarks is not None:
                raw_landmarks = external_landmarks
                pose_source = "external"
                det_status = "OK"
                track_status = "EXTERNAL"
            else:
                raw_landmarks, pose_source, det_status, track_status = self.cv_bridge.estimate_pose(
                    original_rgb,
                    smooth=is_live_video,
                )
            timings["pose_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 3. Image Processing: preprocessing, human/clothing segmentation & preserve mask (Module 02)
            t0 = time.perf_counter()
            ip_out: dict[str, Any] | None = None
            if active_cfg.enable_image_processing and self.ip_bridge.available:
                ip_out = self.ip_bridge.process(
                    original_rgb,
                    landmarks=raw_landmarks if raw_landmarks else None,
                    keypoints_normalized=landmarks_normalized,
                    segmentation_method=active_seg,
                )
            timings["image_processing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            if ip_out is not None:
                work_rgb = ip_out["processed_frame"]
                person_mask = ip_out["person_mask"]
                preserve_mask = ip_out["preserve_mask"]
                agnostic_mask = ip_out["agnostic_mask"]
                agnostic_image = ip_out["clothing_agnostic_image"]
                work_landmarks = ip_out["keypoints_resized"]
                transform_info = ip_out["transform_info"]
                seg_method = str(ip_out.get("segmentation_method", "02_Image_Processing"))
            else:
                work_rgb = original_rgb
                person_mask = None
                preserve_mask = None
                agnostic_mask = None
                agnostic_image = None
                work_landmarks = raw_landmarks
                transform_info = None
                seg_method = "disabled"

            if return_intermediates:
                if person_mask is not None:
                    intermediates["person_mask"] = person_mask
                if preserve_mask is not None:
                    intermediates["preserve_mask"] = preserve_mask
                if agnostic_image is not None:
                    intermediates["agnostic_image"] = agnostic_image

            # 4. Optional Generative AI path (Module 03 — Mohamed Alaa)
            if (
                active_mode == "ai_enhanced"
                and self.ai_bridge.available
                and agnostic_image is not None
                and agnostic_mask is not None
            ):
                t0 = time.perf_counter()
                ai_rgb = self.ai_bridge.infer(
                    agnostic_image=agnostic_image,
                    garment_rgb=loaded_garment.rgb,
                    agnostic_mask=agnostic_mask,
                    person_rgb=work_rgb,
                )
                timings["ai_inference_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                if ai_rgb is not None:
                    final_ai = ai_rgb
                    if active_cfg.restore_original_resolution and transform_info is not None:
                        full_alpha = (agnostic_mask >= 128).astype(np.float32)
                        final_ai = restore_to_original_frame(
                            original_rgb=original_rgb,
                            composited_processed_rgb=ai_rgb,
                            effective_alpha_processed=full_alpha,
                            transform_info=transform_info,
                        )
                    timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
                    return TryOnResult(
                        final_frame=final_ai,
                        success=True,
                        status_message="AI Generative Try-On completed (03_AI_Models).",
                        mode_used="ai_enhanced",
                        pose_source=pose_source,
                        segmentation_method=seg_method,
                        tracking_status=track_status,
                        detection_status=det_status,
                        alignment_status="AI_DIRECT",
                        timings_ms=timings,
                        landmarks=work_landmarks,
                        intermediates=intermediates,
                    )

            # 5. Garment alignment (Module 04)
            t0 = time.perf_counter()
            alignment = self.garment_aligner.align(
                garment=loaded_garment,
                landmarks=work_landmarks,
                frame_shape=work_rgb.shape,
                person_mask=person_mask,
                clothing_type=clothing_type,
                landmarks_normalized=(landmarks_normalized and ip_out is None),
                apply_smoothing=is_live_video,
                config=active_cfg,
            )
            timings["alignment_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            if return_intermediates:
                intermediates["pose_overlay"] = _draw_pose_overlay(
                    work_rgb,
                    work_landmarks,
                    alignment,
                    transform_info=transform_info,
                )

            if not alignment.valid:
                timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
                return TryOnResult(
                    final_frame=original_rgb.copy(),
                    success=False,
                    status_message=(
                        "Could not detect a clear upper-body silhouette or shoulders. "
                        "Step back slightly so your shoulders are visible."
                    ),
                    mode_used="passthrough",
                    pose_source=pose_source,
                    segmentation_method=seg_method,
                    tracking_status=track_status,
                    detection_status=det_status,
                    alignment_status=alignment.status,
                    timings_ms=timings,
                    landmarks=work_landmarks,
                    intermediates=intermediates,
                )

            # 6. Geometric garment warping (Module 04)
            t0 = time.perf_counter()
            warped: WarpedGarment = self.garment_warper.warp(
                garment=loaded_garment,
                alignment=alignment,
                output_shape=work_rgb.shape,
                method=active_warp,
                config=active_cfg,
            )
            timings["warping_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            if return_intermediates:
                intermediates["warped_garment"] = warped.rgba

            # 7. Photometric rendering (Module 04)
            t0 = time.perf_counter()
            rendered: RenderedGarment = self.garment_renderer.render(
                warped=warped,
                person_rgb=work_rgb,
                person_mask=person_mask,
                config=active_cfg,
            )
            timings["rendering_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 7b. Optional Trained PyTorch Neural Try-On Refiner (CP-VTON Attention U-Net)
            want_neural = active_mode == "neural" or (
                active_mode == "auto" and self.neural_refiner.available
            )
            if (
                want_neural
                and self.neural_refiner.available
                and agnostic_image is not None
            ):
                neural_out = self.neural_refiner.refine(
                    person_rgb=work_rgb,
                    agnostic_rgb=agnostic_image,
                    warped_rgb=rendered.rgb,
                    warped_alpha=rendered.alpha,
                    agnostic_mask=agnostic_mask,
                    preserve_mask=preserve_mask,
                    person_mask=person_mask,
                )
                if neural_out is not None:
                    timings["neural_refiner_ms"] = neural_out.latency_ms
                    final_neural = neural_out.image
                    if active_cfg.restore_original_resolution and transform_info is not None:
                        final_neural = restore_to_original_frame(
                            original_rgb=original_rgb,
                            composited_processed_rgb=neural_out.image,
                            effective_alpha_processed=neural_out.effective_alpha,
                            transform_info=transform_info,
                            contact_shadow_processed=rendered.contact_shadow,
                        )
                    timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
                    return TryOnResult(
                        final_frame=final_neural,
                        success=True,
                        status_message=(
                            f"Neural Try-On applied ({warped.method_used.upper()} + "
                            f"Refiner U-Net on {neural_out.device_used.upper()}, "
                            f"{timings['total_ms']:.1f} ms)."
                        ),
                        mode_used=f"neural_{warped.method_used}",
                        pose_source=pose_source,
                        segmentation_method=seg_method,
                        tracking_status=track_status,
                        detection_status=det_status,
                        alignment_status=alignment.status,
                        timings_ms=timings,
                        landmarks=work_landmarks,
                        intermediates=intermediates,
                    )

            # 8. Occlusion-aware compositing & full-resolution restoration (Module 04)
            t0 = time.perf_counter()
            composited: CompositeResult = self.garment_compositor.compose(
                person_rgb=work_rgb,
                rendered=rendered,
                person_mask=person_mask,
                preserve_mask=preserve_mask,
                original_rgb=original_rgb,
                transform_info=transform_info,
                config=active_cfg,
            )
            timings["compositing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            timings["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)

            return TryOnResult(
                final_frame=composited.image,
                success=True,
                status_message=(
                    f"Virtual Try-On applied ({warped.method_used.upper()} warp, "
                    f"{composited.blend_mode} blend, {timings['total_ms']:.1f} ms)."
                ),
                mode_used=f"fast_warp_{warped.method_used}",
                pose_source=pose_source,
                segmentation_method=seg_method,
                tracking_status=track_status,
                detection_status=det_status,
                alignment_status=alignment.status,
                timings_ms=timings,
                landmarks=work_landmarks,
                intermediates=intermediates,
            )

    def close(self) -> None:
        """Release camera/pose/segmentation resources cleanly."""
        with self._lock:
            self.cv_bridge.close()
            self.ip_bridge.close()
            self.garment_loader.clear_cache()


_DEFAULT_ENGINE: TryOnEngine | None = None
_DEFAULT_ENGINE_LOCK = threading.Lock()


def apply_tryon(
    frame: np.ndarray | Image.Image,
    garment_path: str | Path | Image.Image | np.ndarray,
    clothing_type: str = "Tops",
    config: TryOnConfig | None = None,
    return_result: bool = False,
) -> np.ndarray | TryOnResult:
    """
    Simple thread-safe functional entry point for 05_Frontend_Backend (`app.py` / FastAPI).

    By default returns the final dressed RGB numpy frame `(H, W, 3)` uint8.
    Set `return_result=True` to receive the full `TryOnResult` with timings & intermediates.
    """
    global _DEFAULT_ENGINE
    with _DEFAULT_ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = TryOnEngine(config=DEFAULT_TRYON_CONFIG)
        engine = _DEFAULT_ENGINE

    active_cfg = config if config is not None else DEFAULT_TRYON_CONFIG
    result = engine.process_frame(
        frame=frame,
        garment=garment_path,
        clothing_type=clothing_type,
        config=active_cfg,
        return_intermediates=return_result,
    )
    return result if return_result else result.final_frame
