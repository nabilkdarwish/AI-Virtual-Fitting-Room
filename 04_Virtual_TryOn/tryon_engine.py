"""Unified real-time Virtual Try-On Engine integrating 01_CV, 02_IP, 03_AI_Models, and 04_Virtual_TryOn."""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Keep laptop CPU & cooling fans quiet during continuous real-time webcam operation
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np

try:
    from .ai_handoff import AIModelInputBundle, GarmentPreparationPipeline
    from .compositor import CompositedFrame, TryOnCompositor
    from .garment_loader import GarmentItem, LoadedGarment
    from .rendering import GarmentRenderer, RenderedTryOnLayer
    from .tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig
except ImportError:
    from ai_handoff import AIModelInputBundle, GarmentPreparationPipeline
    from compositor import CompositedFrame, TryOnCompositor
    from garment_loader import GarmentItem, LoadedGarment
    from rendering import GarmentRenderer, RenderedTryOnLayer
    from tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig

cv2.setNumThreads(2)


@dataclass
class TryOnFrameOutput:
    """Complete per-frame output returned by VirtualTryOnEngine to demos and 05_Frontend_Backend."""

    output_bgr: np.ndarray  # Final view-mode BGR frame ready for display / streaming
    output_rgb: np.ndarray  # Native-resolution try-on RGB frame
    original_bgr: np.ndarray  # Mirrored/processed input camera BGR frame
    person_detected: bool
    active_garment_ids: list[str]
    active_mode: str  # "ai_neural" | "geometric_fast" | "outfit_layered" | "passthrough"
    device_used: str
    precision_used: str
    peak_vram_mb: float
    total_latency_ms: float
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    live_fps: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class _MaskTemporalStabilizer:
    """EMA temporal stabilizer for async 02_IP masks so silhouette edges stay calm on live video."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(np.clip(alpha, 0.1, 1.0))
        self._state: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._state.clear()

    def smooth(self, key: str, mask_u8: np.ndarray) -> np.ndarray:
        cur = mask_u8.astype(np.float32)
        prev = self._state.get(key)
        if prev is None or prev.shape != cur.shape:
            self._state[key] = cur
            return mask_u8
        blended = self.alpha * cur + (1.0 - self.alpha) * prev
        self._state[key] = blended
        return np.where(blended >= 127.5, 255, 0).astype(np.uint8)


class _AsyncSegmentationWorker:
    """Runs 02_Image_Processing (MediaPipe Multiclass at native 256x256) on a background daemon thread."""

    def __init__(self, ip_mod: Any, target_size: int = 256) -> None:
        self._ip_mod = ip_mod
        live_cfg = ip_mod.ImageProcessingConfig(
            target_width=target_size,
            target_height=target_size,
            denoise_method="none",
            enable_clahe=False,
        )
        self._pipe = ip_mod.ImageProcessingPipeline(config=live_cfg)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: tuple[Any, str] | None = None
        self._latest: dict[str, Any] | None = None
        self._thread = threading.Thread(target=self._loop, name="tryon-ip-worker", daemon=True)
        self._thread.start()

    def reset(self) -> None:
        with self._lock:
            self._pending = None
            self._latest = None

    def submit(self, cv_res: Any, clothing_type: str) -> None:
        with self._lock:
            self._pending = (cv_res, clothing_type)
        self._event.set()

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest

    def run_sync(self, cv_res: Any, clothing_type: str) -> dict[str, Any]:
        out = self._pipe.process_cv_result(
            cv_res,
            segmentation_method="mediapipe",
            catalog_clothing_type=clothing_type,
        )
        with self._lock:
            self._latest = out
        return out

    def _loop(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.05)
            self._event.clear()
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None or self._stop:
                continue
            cv_res, ctype = job
            try:
                out = self._pipe.process_cv_result(
                    cv_res,
                    segmentation_method="mediapipe",
                    catalog_clothing_type=ctype,
                )
                with self._lock:
                    self._latest = out
            except Exception:
                pass

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)
        self._pipe.close()


class VirtualTryOnEngine:
    """Master end-to-end engine uniting 01_CV, 02_IP, 03_AI_Models, and 04_Virtual_TryOn."""

    def __init__(
        self,
        config: TryOnConfig = DEFAULT_TRYON_CONFIG,
        *,
        device: str = "auto",
        mirror_live_input: bool = True,
        enable_ai: bool | None = None,
    ) -> None:
        self.config = config
        self._device_pref = device
        self._mirror_live = mirror_live_input
        self._enable_ai = config.enable_ai_refiner if enable_ai is None else bool(enable_ai)

        for p in (PROJECT_ROOT, PROJECT_ROOT / "01_Computer_Vision"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        from frame_processor import FrameProcessor
        from vision_config import VisionConfig

        self._ip_mod = importlib.import_module("02_Image_Processing")
        self._ai_mod = importlib.import_module("03_AI_Models")

        # Separate live (smoothed, mirrored) and static-photo (unsmoothed, unmirrored) CV processors
        self._fp_live = FrameProcessor(
            config=VisionConfig(
                headless=True,
                static_image_mode=False,
                mirror_flip=mirror_live_input,
            )
        )
        self._fp_static = FrameProcessor(
            config=VisionConfig(
                headless=True,
                static_image_mode=True,
                mirror_flip=False,
                smoothing_method="none",
            )
        )

        # Async background segmentation for live video + full-res synchronous segmentation for static photos
        self._ip_worker = _AsyncSegmentationWorker(self._ip_mod, target_size=config.async_mask_resolution)
        self._ip_static = self._ip_mod.ImageProcessingPipeline(config=self._ip_mod.DEFAULT_CONFIG)
        self._mask_stabilizer = _MaskTemporalStabilizer(alpha=0.35)

        # 04_Virtual_TryOn core subsystems (fast stride=8 live TPS + full outfit renderer + HD compositor)
        live_prep_cfg = TryOnConfig(
            tps_grid_stride=max(4, min(8, config.tps_grid_stride * 2)) if config.tps_grid_stride <= 4 else config.tps_grid_stride,
            alignment_smoothing_alpha=config.alignment_smoothing_alpha,
            render_unsharp_amount=config.render_unsharp_amount,
            compositor_edge_feather_px=config.compositor_edge_feather_px,
            compositor_temporal_alpha=config.compositor_temporal_alpha,
        )
        self.prep_top = GarmentPreparationPipeline(config=live_prep_cfg)
        self.prep_bottom = GarmentPreparationPipeline(config=live_prep_cfg)
        # Share the exact same catalog & RGBA cache between top and bottom preparation pipelines
        self.prep_bottom.loader = self.prep_top.loader
        self.loader = self.prep_top.loader

        self.renderer = GarmentRenderer(config=config)
        self.compositor = TryOnCompositor(config=config)

        # Lazy-loaded 03_AI_Models refiner (CUDA FP16 + auto CPU fallback)
        self._ai_model: Any | None = None
        self._ai_load_error: str | None = None

        # Active session selection & static-photo cache
        self._lock = threading.RLock()
        self._active_top_id: str | None = None
        self._active_bottom_id: str | None = None
        self._last_live_ctype: str | None = None
        self._static_cv_cache: dict[tuple[int, int, int], Any] = {}
        self._static_ip_cache: dict[tuple[int, int, int, str], dict[str, Any]] = {}
        self._smoothed_fps: float = 14.0
        self._last_frame_t: float | None = None
        self._last_status: dict[str, Any] = {
            "device_used": "uninitialized",
            "precision_used": "fp16",
            "peak_vram_mb": 0.0,
            "live_fps": 0.0,
        }

    def __enter__(self) -> VirtualTryOnEngine:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get_ai_model(self) -> Any | None:
        if not self._enable_ai:
            return None
        if self._ai_model is None and self._ai_load_error is None:
            try:
                self._ai_model = self._ai_mod.TryOnRefinerVTONModel(device=self._device_pref)
            except Exception as exc:
                self._ai_load_error = str(exc)
        return self._ai_model

    # ---- Catalog & Session Management (for demos & 05_Frontend_Backend) ----

    def list_catalog(
        self,
        *,
        target_category: str | None = None,
        clothing_type: str | None = None,
        color: str | None = None,
        hd_only: bool = False,
        limit: int | None = None,
    ) -> list[GarmentItem]:
        """Browse the modesty-filtered clothing catalog across Men, Women, Boys, and Girls."""
        items = self.loader.list_items(
            target_category=target_category,
            clothing_type=clothing_type,
            hd_only=hd_only,
        )
        if color:
            c_cf = color.strip().casefold()
            items = [it for it in items if c_cf in it.color.casefold()]
        if limit is not None:
            items = items[: max(0, int(limit))]
        return items

    def select_garment(self, garment: str | Path | GarmentItem | None) -> None:
        """Select a single garment (auto-detects Tops vs Bottoms and clears opposite slot)."""
        with self._lock:
            if garment is None:
                self._active_top_id = None
                self._active_bottom_id = None
            else:
                loaded = self.loader.load(garment)
                if loaded.clothing_type == "Other":
                    raise ValueError(
                        "This catalog item is a set or accessory and cannot be fitted as a single garment."
                    )
                pid = str(loaded.metadata.get("product_id", garment))
                if loaded.clothing_type == "Bottoms":
                    self._active_top_id = None
                    self._active_bottom_id = pid
                else:
                    self._active_top_id = pid
                    self._active_bottom_id = None
            self.reset_session()

    def select_outfit(
        self,
        top_id: str | None = None,
        bottom_id: str | None = None,
    ) -> None:
        """Select a single item or a simultaneous full outfit (Top + Bottom)."""
        with self._lock:
            top = self.loader.load(top_id) if top_id is not None else None
            bottom = self.loader.load(bottom_id) if bottom_id is not None else None
            if top is not None and top.clothing_type not in {"Tops", "Dresses"}:
                raise ValueError(f"{top_id} is {top.clothing_type}; only Tops or Dresses fit the top slot.")
            if bottom is not None and bottom.clothing_type != "Bottoms":
                raise ValueError(f"{bottom_id} is {bottom.clothing_type}; only Bottoms fit the bottom slot.")
            if top is not None and top.clothing_type == "Dresses" and bottom is not None:
                raise ValueError("A Dress is a full-body garment and cannot be combined with Bottoms.")
            self._active_top_id = top_id
            self._active_bottom_id = bottom_id
            self.reset_session()

    def reset_session(self) -> None:
        """Reset all temporal smoothers cleanly (call on garment, source, or user change)."""
        with self._lock:
            self.prep_top.aligner.reset_temporal_state()
            self.prep_bottom.aligner.reset_temporal_state()
            self.compositor.reset_temporal_state()
            self._mask_stabilizer.reset()
            self._ip_worker.reset()
            self._last_live_ctype = None

    def get_status(self) -> dict[str, Any]:
        """Return live engine telemetry for UI HUD or 05_Frontend_Backend status endpoints."""
        with self._lock:
            return {
                "active_top_id": self._active_top_id,
                "active_bottom_id": self._active_bottom_id,
                "ai_enabled": self._enable_ai,
                "ai_error": self._ai_load_error,
                **self._last_status,
            }

    # ---- Core Real-Time Frame Processing ----

    def _project_live_masks(
        self,
        frame_rgb: np.ndarray,
        kp_dict: dict[str, Any],
        cached_ip: dict[str, Any] | None,
        work_size: int,
    ) -> dict[str, Any]:
        """Project latest async 256x256 masks onto the CURRENT live camera frame at work_size."""
        resized_frame, t_info = self._ip_mod.resize_with_padding(frame_rgb, (work_size, work_size))
        kp_resized = self._ip_mod.map_keypoints_to_resized(kp_dict, t_info, normalized=False)

        if cached_ip is None:
            empty = np.zeros((work_size, work_size), dtype=np.uint8)
            return {
                "processed_frame": resized_frame,
                "clothing_agnostic_image": resized_frame,
                "agnostic_mask": empty,
                "upper_agnostic_mask": empty,
                "lower_agnostic_mask": empty,
                "full_agnostic_mask": empty,
                "preserve_mask": empty,
                "person_mask": empty,
                "keypoints_resized": kp_resized,
                "transform_info": t_info,
            }

        def _rs(key: str) -> np.ndarray:
            m = cached_ip.get(key)
            if m is None:
                return np.zeros((work_size, work_size), dtype=np.uint8)
            out = (
                m
                if m.shape[:2] == (work_size, work_size)
                else cv2.resize(m, (work_size, work_size), interpolation=cv2.INTER_LINEAR)
            )
            return self._mask_stabilizer.smooth(key, out)

        ag_mask = _rs("agnostic_mask")
        up_mask = _rs("upper_agnostic_mask")
        lo_mask = _rs("lower_agnostic_mask")
        full_mask = _rs("full_agnostic_mask")
        pr_mask = _rs("preserve_mask")
        pe_mask = _rs("person_mask")
        ag_img = self._ip_mod.create_agnostic_image(resized_frame, ag_mask)

        cached_waist = cached_ip.get("waist_split_y")
        cached_src = cached_ip.get("agnostic_mask")
        if cached_waist is not None and cached_src is not None and cached_src.shape[0] > 0:
            scaled_waist = int(round(float(cached_waist) * (work_size / float(cached_src.shape[0]))))
        else:
            scaled_waist = cached_waist

        return {
            "processed_frame": resized_frame,
            "clothing_agnostic_image": ag_img,
            "agnostic_mask": ag_mask,
            "upper_agnostic_mask": up_mask,
            "lower_agnostic_mask": lo_mask,
            "full_agnostic_mask": full_mask,
            "preserve_mask": pr_mask,
            "person_mask": pe_mask,
            "keypoints_resized": kp_resized,
            "transform_info": t_info,
            "garment_structure": cached_ip.get("garment_structure"),
            "active_target": cached_ip.get("active_target"),
            "waist_split_y": scaled_waist,
            "body_profile": cached_ip.get("body_profile", {}),
        }

    def _render_single_layer(
        self,
        prep: GarmentPreparationPipeline,
        garment: LoadedGarment,
        cv_res: Any,
        ip_out: dict[str, Any],
        *,
        live_mode: bool,
        use_ai: bool,
        base_person_override: np.ndarray | None = None,
    ) -> tuple[RenderedTryOnLayer, float, float]:
        """Prepare warped garment + run AI refiner (or fast geometric fallback) for one garment slot."""
        slot_ip = dict(ip_out)
        if garment.clothing_type == "Bottoms" and "lower_agnostic_mask" in ip_out:
            slot_ip["agnostic_mask"] = ip_out["lower_agnostic_mask"]
        elif garment.clothing_type == "Dresses" and "full_agnostic_mask" in ip_out:
            slot_ip["agnostic_mask"] = ip_out["full_agnostic_mask"]
        elif garment.clothing_type == "Tops" and "upper_agnostic_mask" in ip_out:
            slot_ip["agnostic_mask"] = ip_out["upper_agnostic_mask"]

        # Keep the inpainting image aligned with the slot-specific mask selected above.
        if "agnostic_mask" in slot_ip and slot_ip.get("processed_frame") is not None:
            slot_ip["clothing_agnostic_image"] = self._ip_mod.create_agnostic_image(
                slot_ip["processed_frame"], slot_ip["agnostic_mask"]
            )

        if base_person_override is not None:
            slot_ip["processed_frame"] = base_person_override
            slot_ip["clothing_agnostic_image"] = self._ip_mod.create_agnostic_image(
                base_person_override, slot_ip["agnostic_mask"]
            )

        t_w0 = time.perf_counter()
        bundle: AIModelInputBundle = prep.prepare_for_ai_models(
            garment=garment,
            frame_or_cv_result=cv_res,
            ip_output=slot_ip,
            warp_mode="tps",
            apply_temporal_smoothing=live_mode,
        )
        warp_ms = (time.perf_counter() - t_w0) * 1000.0

        t_r0 = time.perf_counter()
        ai_model = self._get_ai_model() if use_ai else None
        if ai_model is not None:
            req = self._ai_mod.TryOnInferenceRequest.from_handoff(bundle.to_dict())
            ai_res = ai_model.infer(req)
            layer = self.renderer.refine_ai_output(ai_res, bundle)
        else:
            layer = self.renderer.render_geometric_fallback(bundle)
        render_ms = (time.perf_counter() - t_r0) * 1000.0
        return layer, warp_ms, render_ms

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        garment_id: str | Path | GarmentItem | None = None,
        clothing_type: str | None = None,
        top_id: str | Path | GarmentItem | None = None,
        bottom_id: str | Path | GarmentItem | None = None,
        live_mode: bool = True,
        use_ai: bool | None = None,
        view_mode: str = "mirror",
        split_ratio: float = 0.5,
    ) -> TryOnFrameOutput:
        """Run full end-to-end Virtual Try-On on a BGR camera/photo frame."""
        t_total0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame_bgr must be a non-empty BGR image.")

        with self._lock:
            run_ai = self._enable_ai if use_ai is None else bool(use_ai)

            # Resolve garments to wear (explicit args override active session slots)
            eff_top: LoadedGarment | None = None
            eff_bottom: LoadedGarment | None = None
            if garment_id is not None:
                loaded = self.loader.load(garment_id, clothing_type=clothing_type)
                if loaded.clothing_type == "Other":
                    raise ValueError(
                        "This catalog item is a set or accessory and cannot be fitted as a single garment."
                    )
                if loaded.clothing_type == "Bottoms":
                    eff_bottom = loaded
                else:
                    eff_top = loaded
            else:
                t_sel = top_id if top_id is not None else self._active_top_id
                b_sel = bottom_id if bottom_id is not None else self._active_bottom_id
                if t_sel is not None:
                    eff_top = self.loader.load(t_sel)
                if b_sel is not None:
                    eff_bottom = self.loader.load(b_sel)

            if eff_top is not None and eff_top.clothing_type not in {"Tops", "Dresses"}:
                raise ValueError(f"Selected top is {eff_top.clothing_type}; only Tops or Dresses can use that slot.")
            if eff_bottom is not None and eff_bottom.clothing_type != "Bottoms":
                raise ValueError(f"Selected bottom is {eff_bottom.clothing_type}; only Bottoms can use that slot.")
            if eff_top is not None and eff_top.clothing_type == "Dresses" and eff_bottom is not None:
                raise ValueError("A Dress is a full-body garment and cannot be combined with Bottoms.")

            # 1. Stage 01 — Computer Vision (Human Detection + Pose + Tracking)
            t_cv0 = time.perf_counter()
            static_sig: tuple[int, int, int] | None = None
            if live_mode:
                cv_res = self._fp_live.process_frame(frame_bgr)
            else:
                # Lightweight deterministic fingerprint for static studio photo reuse (avoids redundant 230ms loops)
                static_sig = (
                    frame_bgr.shape[0],
                    frame_bgr.shape[1],
                    int(frame_bgr[::32, ::32].sum()),
                )
                cv_res = self._static_cv_cache.get(static_sig)
                if cv_res is None:
                    cv_res = self._fp_static.process_frame(frame_bgr)
                    if len(self._static_cv_cache) >= 8:
                        self._static_cv_cache.clear()
                    self._static_cv_cache[static_sig] = cv_res
            cv_ms = (time.perf_counter() - t_cv0) * 1000.0

            orig_rgb, kp_dict = cv_res.to_handoff_tuple()
            orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)

            # Passthrough cleanly if no garment selected or no person detected
            if (eff_top is None and eff_bottom is None) or not cv_res.person_detected:
                tot_ms = (time.perf_counter() - t_total0) * 1000.0
                return TryOnFrameOutput(
                    output_bgr=orig_bgr,
                    output_rgb=orig_rgb,
                    original_bgr=orig_bgr,
                    person_detected=bool(cv_res.person_detected),
                    active_garment_ids=[],
                    active_mode="passthrough",
                    device_used="cpu",
                    precision_used="fp32",
                    peak_vram_mb=0.0,
                    total_latency_ms=round(tot_ms, 2),
                    stage_timings_ms={"cv_ms": round(cv_ms, 2)},
                    live_fps=round(self._smoothed_fps, 1),
                )

            # 2. Stage 02 — Image Processing (Async 256x256 in live mode, Cached Sync 512x512 on static photos)
            t_ip0 = time.perf_counter()
            if eff_bottom is not None and eff_top is None:
                primary_ctype = "Bottoms"
            elif eff_top is not None and eff_bottom is None:
                primary_ctype = eff_top.clothing_type
            else:
                primary_ctype = "Tops"
            if live_mode:
                if self._ip_worker.get_latest() is None or self._last_live_ctype != primary_ctype:
                    self._mask_stabilizer.reset()
                    self._ip_worker.run_sync(cv_res, primary_ctype)
                    self._last_live_ctype = primary_ctype
                else:
                    self._ip_worker.submit(cv_res, primary_ctype)
                ip_out = self._project_live_masks(
                    orig_rgb,
                    kp_dict,
                    self._ip_worker.get_latest(),
                    work_size=self.config.work_resolution,
                )
            else:
                assert static_sig is not None
                ip_key = (*static_sig, primary_ctype)
                ip_out = self._static_ip_cache.get(ip_key)
                if ip_out is None:
                    ip_out = self._ip_static.process_cv_result(
                        cv_res,
                        segmentation_method="mediapipe",
                        catalog_clothing_type=primary_ctype,
                    )
                    if len(self._static_ip_cache) >= 16:
                        self._static_ip_cache.clear()
                    self._static_ip_cache[ip_key] = ip_out
            ip_ms = (time.perf_counter() - t_ip0) * 1000.0

            # 3. Stage 04 Alignment/Warping + Stage 03 AI Models + Stage 04 Rendering
            active_ids: list[str] = []
            warp_ms = 0.0
            render_ms = 0.0
            final_layer: RenderedTryOnLayer

            if eff_bottom is not None and eff_top is not None:
                # Full Outfit Mode: render Pants FIRST, then render Top cleanly OVER the waistband!
                b_layer, w_b, r_b = self._render_single_layer(
                    self.prep_bottom,
                    eff_bottom,
                    cv_res,
                    ip_out,
                    live_mode=live_mode,
                    use_ai=run_ai,
                )
                t_layer, w_t, r_t = self._render_single_layer(
                    self.prep_top,
                    eff_top,
                    cv_res,
                    ip_out,
                    live_mode=live_mode,
                    use_ai=run_ai,
                    base_person_override=b_layer.rendered_rgb,
                )
                final_layer = self.renderer.combine_outfit_layers(b_layer, t_layer)
                warp_ms = w_b + w_t
                render_ms = r_b + r_t + final_layer.latency_ms
                active_ids = [
                    str(eff_top.metadata.get("product_id", "top")),
                    str(eff_bottom.metadata.get("product_id", "bottom")),
                ]
            elif eff_bottom is not None:
                final_layer, warp_ms, render_ms = self._render_single_layer(
                    self.prep_bottom,
                    eff_bottom,
                    cv_res,
                    ip_out,
                    live_mode=live_mode,
                    use_ai=run_ai,
                )
                active_ids = [str(eff_bottom.metadata.get("product_id", "bottom"))]
            else:
                assert eff_top is not None
                final_layer, warp_ms, render_ms = self._render_single_layer(
                    self.prep_top,
                    eff_top,
                    cv_res,
                    ip_out,
                    live_mode=live_mode,
                    use_ai=run_ai,
                )
                active_ids = [str(eff_top.metadata.get("product_id", "top"))]

            # 4. Stage 04 Compositor — Un-pad back to 100%-native HD camera resolution (ZERO black bars!)
            comp: CompositedFrame = self.compositor.composite(
                original_rgb=orig_rgb,
                rendered_layer=final_layer,
                transform_info=ip_out.get("transform_info"),
                apply_temporal_polish=live_mode,
            )
            display_bgr = self.compositor.build_view(
                original_bgr=orig_bgr,
                tryon_bgr=comp.output_bgr,
                mode=view_mode,
                split_ratio=split_ratio,
            )

            now_t = time.perf_counter()
            tot_ms = (now_t - t_total0) * 1000.0
            if live_mode:
                if self._last_frame_t is not None:
                    dt = max(now_t - self._last_frame_t, 1e-4)
                    self._smoothed_fps = 0.25 * (1.0 / dt) + 0.75 * self._smoothed_fps
                self._last_frame_t = now_t
                cur_fps = self._smoothed_fps
            else:
                cur_fps = 1000.0 / max(tot_ms, 1.0)

            dev_used = str(final_layer.metadata.get("device_used", "cpu"))
            prec_used = str(final_layer.metadata.get("precision_used", "fp32"))
            vram_mb = float(final_layer.metadata.get("peak_vram_mb", 0.0))

            self._last_status = {
                "device_used": dev_used,
                "precision_used": prec_used,
                "peak_vram_mb": round(vram_mb, 2),
                "live_fps": round(cur_fps, 1),
                "total_latency_ms": round(tot_ms, 2),
            }

            return TryOnFrameOutput(
                output_bgr=display_bgr,
                output_rgb=comp.output_rgb,
                original_bgr=orig_bgr,
                person_detected=True,
                active_garment_ids=active_ids,
                active_mode=final_layer.mode_used,
                device_used=dev_used,
                precision_used=prec_used,
                peak_vram_mb=round(vram_mb, 2),
                total_latency_ms=round(tot_ms, 2),
                stage_timings_ms={
                    "cv_ms": round(cv_ms, 2),
                    "ip_ms": round(ip_ms, 2),
                    "warp_ms": round(warp_ms, 2),
                    "render_ai_ms": round(render_ms, 2),
                    "composite_ms": round(comp.latency_ms, 2),
                },
                live_fps=round(cur_fps, 1),
                metadata={
                    "view_mode": view_mode,
                    "garment_structure": ip_out.get("garment_structure"),
                },
            )

    def close(self) -> None:
        """Release camera-free background threads, MediaPipe models, and GPU VRAM cleanly."""
        with self._lock:
            self._ip_worker.close()
            self._ip_static.close()
            self._fp_live.close()
            self._fp_static.close()
            if self._ai_model is not None:
                try:
                    self._ai_model.unload()
                except Exception:
                    pass
                self._ai_model = None
