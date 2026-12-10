"""Central Virtual Try-On orchestrator composing Modules 01, 02, 03, and 04 via formal contracts."""

from __future__ import annotations

import atexit
import threading
import time
import weakref
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from .compositor import CompositeResult, GarmentCompositor, restore_to_original_frame
    from .contracts import (
        GenerativeModelBridgeProtocol,
        ImageProcessingBridgeProtocol,
        NeuralRefinerProtocol,
        PoseBridgeProtocol,
        TryOnResult,
    )
    from .garment_alignment import GarmentAligner
    from .garment_loader import GarmentLoader, LoadedGarment
    from .garment_warping import GarmentWarper, WarpedGarment
    from .module_bridges import (
        AIModelBridge,
        CVModuleBridge,
        ImageProcessingBridge,
        _AIModelBridge,
        _CVModuleBridge,
        _ImageProcessingBridge,
        _MediaPipeTasksPoseAdapter,
        _draw_pose_overlay,
        _load_sibling_module,
        draw_pose_overlay,
        load_sibling_module,
    )
    from .neural_refiner import NeuralTryOnRefiner
    from .rendering import GarmentRenderer, RenderedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig
except ImportError:
    from compositor import CompositeResult, GarmentCompositor, restore_to_original_frame
    from contracts import (
        GenerativeModelBridgeProtocol,
        ImageProcessingBridgeProtocol,
        NeuralRefinerProtocol,
        PoseBridgeProtocol,
        TryOnResult,
    )
    from garment_alignment import GarmentAligner
    from garment_loader import GarmentLoader, LoadedGarment
    from garment_warping import GarmentWarper, WarpedGarment
    from module_bridges import (
        AIModelBridge,
        CVModuleBridge,
        ImageProcessingBridge,
        _AIModelBridge,
        _CVModuleBridge,
        _ImageProcessingBridge,
        _MediaPipeTasksPoseAdapter,
        _draw_pose_overlay,
        _load_sibling_module,
        draw_pose_overlay,
        load_sibling_module,
    )
    from neural_refiner import NeuralTryOnRefiner
    from rendering import GarmentRenderer, RenderedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig


__all__ = [
    "TryOnEngine",
    "TryOnResult",
    "apply_tryon",
    "load_sibling_module",
    "_load_sibling_module",
    "_CVModuleBridge",
    "_ImageProcessingBridge",
    "_AIModelBridge",
    "_MediaPipeTasksPoseAdapter",
    "_draw_pose_overlay",
]


def _ensure_rgb_uint8(
    frame: np.ndarray | Image.Image,
    max_side: int | None = 1920,
) -> np.ndarray:
    """Normalize PIL or numpy frames into contiguous uint8 RGB with EXIF transposition & size cap."""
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


def _weak_close(ref: weakref.ReferenceType[TryOnEngine]) -> None:
    inst = ref()
    if inst is not None:
        try:
            inst.close()
        except Exception:
            pass


class TryOnEngine:
    """
    Thread-safe end-to-end Virtual Try-On orchestrator following Dependency Inversion (DIP).

    Accepts optional injected bridges conforming to `contracts.py` Protocols so every stage
    is independently testable, mockable, and swappable.
    """

    def __init__(
        self,
        config: TryOnConfig | None = None,
        *,
        cv_bridge: PoseBridgeProtocol | None = None,
        ip_bridge: ImageProcessingBridgeProtocol | None = None,
        ai_bridge: GenerativeModelBridgeProtocol | None = None,
        neural_refiner: NeuralRefinerProtocol | None = None,
    ) -> None:
        self.config = (config or TryOnConfig()).validate()
        self._lock = threading.RLock()
        self._last_was_live: bool = False

        self.garment_loader = GarmentLoader(config=self.config)
        self.garment_aligner = GarmentAligner(config=self.config)
        self.garment_warper = GarmentWarper(config=self.config)
        self.garment_renderer = GarmentRenderer(config=self.config)
        self.garment_compositor = GarmentCompositor(config=self.config)

        self.cv_bridge: Any = cv_bridge if cv_bridge is not None else CVModuleBridge(config=self.config)
        self.ip_bridge: Any = (
            ip_bridge if ip_bridge is not None else ImageProcessingBridge(config=self.config)
        )
        self.ai_bridge: Any = ai_bridge if ai_bridge is not None else AIModelBridge()
        self.neural_refiner: Any = (
            neural_refiner
            if neural_refiner is not None
            else NeuralTryOnRefiner(checkpoint_path=self.config.neural_checkpoint_path)
        )

        # Ensure MediaPipe native C++ handles close cleanly prior to Python interpreter teardown
        atexit.register(_weak_close, weakref.ref(self))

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
                "connected": getattr(self.cv_bridge, "pose_mod", None) is not None,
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

    def open_laptop_camera(
        self,
        camera_index: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        target_fps: int = 20,
    ) -> Any:
        """Open the laptop webcam via Youssef's `01_Computer_Vision.CameraManager`."""
        cam_mod = getattr(self.cv_bridge, "camera_mod", None)
        vcfg_mod = getattr(self.cv_bridge, "vision_cfg_mod", None)
        if cam_mod is None or vcfg_mod is None:
            raise RuntimeError("01_Computer_Vision.CameraManager is not available.")
        vcfg = vcfg_mod.VisionConfig(
            camera_index=camera_index,
            frame_width=frame_width,
            frame_height=frame_height,
            target_fps=target_fps,
            mirror_flip=self.config.mirror_webcam_frames,
        )
        return cam_mod.CameraManager(config=vcfg).open()

    def preview_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        mirror_flip: bool | None = None,
        draw_pose: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, str]:
        """Return mirrored RGB webcam frame (+ optional pose overlay) before any garment is selected."""
        with self._lock:
            do_flip = self.config.mirror_webcam_frames if mirror_flip is None else bool(mirror_flip)
            working = cv2.flip(frame_bgr, 1) if do_flip else frame_bgr
            rgb = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
            if not draw_pose:
                return rgb, None, "PREVIEW"
            lms, _, det_status, _ = self.cv_bridge.estimate_pose(rgb, smooth=True)
            overlay = draw_pose_overlay(rgb, lms, alignment=None, transform_info=None)
            return rgb, overlay, det_status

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
        """Execute the full Virtual Try-On pipeline on an RGB frame and target garment."""
        with self._lock:
            t_total = time.perf_counter()
            timings: dict[str, float] = {}
            intermediates: dict[str, np.ndarray] = {}

            active_cfg = config.validate() if config is not None else self.config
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
                pose_source, det_status, track_status = "external", "OK", "EXTERNAL"
            else:
                raw_landmarks, pose_source, det_status, track_status = self.cv_bridge.estimate_pose(
                    original_rgb, smooth=is_live_video
                )
            timings["pose_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 3. Image Processing: preprocessing, segmentation & occlusion masks (Module 02)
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
                person_mask = preserve_mask = agnostic_mask = agnostic_image = None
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
                intermediates["pose_overlay"] = draw_pose_overlay(
                    work_rgb, work_landmarks, alignment, transform_info=transform_info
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

            # 7b. Trained PyTorch Neural Try-On Refiner (when selected or auto with checkpoint)
            want_neural = active_mode == "neural" or (
                active_mode == "auto" and self.neural_refiner.available
            )
            if want_neural and self.neural_refiner.available and agnostic_image is not None:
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
        """Release camera, pose, segmentation, and garment cache resources cleanly."""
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
    """Thread-safe functional entry point for external callers (`app.py` / FastAPI / CLI)."""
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
