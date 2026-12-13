"""FP16-accelerated VTON inference engine with automatic CPU fallback (`model_inference.py`)."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import torch

try:
    from .model_config import DEFAULT_MODEL_CONFIG, ModelConfig
    from .model_interface import BaseVTONModel, TryOnInferenceRequest, TryOnInferenceResult
    from .model_loader import LoadedModelHandle
    from .model_manager import ModelManager, clear_gpu_cache
except ImportError:
    from model_config import DEFAULT_MODEL_CONFIG, ModelConfig
    from model_interface import BaseVTONModel, TryOnInferenceRequest, TryOnInferenceResult
    from model_loader import LoadedModelHandle
    from model_manager import ModelManager, clear_gpu_cache


def _normalize_mask_01(mask: np.ndarray | None, h: int, w: int) -> np.ndarray:
    """Convert any 2D/3D uint8 or float mask into float32 (h, w) in [0.0, 1.0]."""
    if mask is None:
        return np.zeros((h, w), dtype=np.float32)
    m2 = mask[:, :, 0] if mask.ndim == 3 else mask
    if m2.shape[:2] != (h, w):
        m2 = cv2.resize(m2.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        m2 = m2.astype(np.float32)
    if float(m2.max()) > 1.0:
        m2 = m2 / 255.0
    return np.clip(m2, 0.0, 1.0).astype(np.float32)


def pack_refiner_tensors(
    request: TryOnInferenceRequest,
    input_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack standardized TryOnInferenceRequest into 10-channel input `(10, S, S)` + `(wp_01, wp_a)`."""
    s = int(input_size)
    ag_rgb = cv2.resize(request.agnostic_image, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    wp_rgb = cv2.resize(request.aligned_garment_rgb, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    wp_a = _normalize_mask_01(request.aligned_garment_alpha, s, s)
    ag_m = _normalize_mask_01(request.clothing_mask, s, s)
    pr_m = _normalize_mask_01(request.preserve_mask, s, s)
    pe_m = _normalize_mask_01(request.person_mask, s, s)

    ag_norm = ag_rgb.transpose(2, 0, 1) * 2.0 - 1.0
    wp_norm = wp_rgb.transpose(2, 0, 1) * 2.0 - 1.0
    wp_01 = wp_rgb.transpose(2, 0, 1)

    x = np.concatenate(
        [
            ag_norm,
            wp_norm,
            wp_a[None, :, :],
            ag_m[None, :, :],
            pr_m[None, :, :],
            pe_m[None, :, :],
        ],
        axis=0,
    ).astype(np.float32)
    return x, wp_01.astype(np.float32), wp_a[None, :, :].astype(np.float32)


class TryOnRefinerVTONModel(BaseVTONModel):
    """Real-time GPU FP16 / CPU neural Virtual Try-On model implementing `BaseVTONModel`."""

    def __init__(
        self,
        config: ModelConfig = DEFAULT_MODEL_CONFIG,
        manager: ModelManager | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config
        self.manager = manager or ModelManager(config=config)
        self._requested_device = device
        self._handle: LoadedModelHandle | None = None

    @property
    def model_id(self) -> str:
        return "tryon_refiner"

    @property
    def is_loaded(self) -> bool:
        return self._handle is not None

    @property
    def handle(self) -> LoadedModelHandle:
        if self._handle is None:
            self._handle = self.manager.get_model(
                model_id=self.model_id,
                device=self._requested_device,
            )
        return self._handle

    def _run_forward(
        self,
        handle: LoadedModelHandle,
        x_np: np.ndarray,
        wp_01_np: np.ndarray,
        wp_a_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Execute single forward pass on handle.device with FP16 autocast on CUDA."""
        dev = handle.device
        x_t = torch.from_numpy(x_np[None, ...]).to(dev, non_blocking=(dev == "cuda"))
        wp_t = torch.from_numpy(wp_01_np[None, ...]).to(dev, non_blocking=(dev == "cuda"))
        wa_t = torch.from_numpy(wp_a_np[None, ...]).to(dev, non_blocking=(dev == "cuda"))

        peak_vram_mb = 0.0
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()

        with torch.inference_mode():
            if dev == "cuda" and handle.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, rendered_t, mask_t = handle.model(x_t, wp_t, wa_t)
            else:
                _, rendered_t, mask_t = handle.model(x_t, wp_t, wa_t)
            if dev == "cuda":
                torch.cuda.synchronize()
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)

        rendered_small = np.clip(
            rendered_t[0].float().cpu().numpy().transpose(1, 2, 0) * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8)
        comp_mask_small = np.clip(mask_t[0, 0].float().cpu().numpy(), 0.0, 1.0).astype(np.float32)
        return rendered_small, comp_mask_small, peak_vram_mb

    def infer(self, request: TryOnInferenceRequest) -> TryOnInferenceResult:
        """Run neural try-on synthesis with LAB color-fidelity fusion and strict skin/bg protection."""
        t0 = time.perf_counter()
        handle = self.handle
        h, w = request.person_image.shape[:2]

        x_np, wp_01_np, wp_a_np = pack_refiner_tensors(request, input_size=handle.input_size)

        fallback_triggered = False
        try:
            rendered_small, comp_mask_small, peak_vram_mb = self._run_forward(
                handle, x_np, wp_01_np, wp_a_np
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if handle.device == "cuda" and self.config.enable_cpu_fallback:
                handle = self.manager.fallback_to_cpu(handle, reason=f"CUDA inference error: {exc}")
                self._handle = handle
                fallback_triggered = True
                rendered_small, comp_mask_small, peak_vram_mb = self._run_forward(
                    handle, x_np, wp_01_np, wp_a_np
                )
            else:
                raise

        # Upscale neural rendered layer & learned composition mask to full working resolution
        rendered_u8 = cv2.resize(rendered_small, (w, h), interpolation=cv2.INTER_CUBIC)
        rendered_f = rendered_u8.astype(np.float32)
        comp_mask_full = np.clip(
            cv2.resize(comp_mask_small, (w, h), interpolation=cv2.INTER_LINEAR),
            0.0,
            1.0,
        ).astype(np.float32)

        # High-Resolution Color-Fidelity Fusion in CIE LAB space:
        # Transfers learned neural folds & room lighting into the sharp aligned garment
        # without washing out logos, patterns, or true garment hue.
        wa_full = _normalize_mask_01(request.aligned_garment_alpha, h, w)
        wp_rgb = request.aligned_garment_rgb
        if wp_rgb.shape[:2] != (h, w):
            wp_rgb = cv2.resize(wp_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

        wp_lab = cv2.cvtColor(wp_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        rd_lab = cv2.cvtColor(rendered_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ratio = np.clip((rd_lab[:, :, 0] + 18.0) / (wp_lab[:, :, 0] + 18.0), 0.78, 1.18)
        l_ratio = cv2.GaussianBlur(l_ratio, (9, 9), 0)

        w_shade = float(np.clip(self.config.shading_blend_weight, 0.0, 1.0))
        shaded_lab = wp_lab.copy()
        shaded_lab[:, :, 0] = np.clip(
            wp_lab[:, :, 0] * ((1.0 - w_shade) + w_shade * l_ratio),
            0.0,
            255.0,
        )
        shaded_warped = cv2.cvtColor(shaded_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

        # Combine sharp core garment texture with soft neural boundary/collar synthesis
        core_u8 = cv2.erode(
            (wa_full >= 0.5).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        core_f = cv2.GaussianBlur(core_u8.astype(np.float32) / 255.0, (9, 9), 0)
        fidelity_mask = np.clip(
            np.maximum(comp_mask_full, self.config.core_texture_fidelity * core_f),
            0.0,
            1.0,
        )
        cm3 = (fidelity_mask * wa_full)[:, :, None]
        synth_full = cm3 * shaded_warped + (1.0 - cm3) * rendered_f

        # Strict edit zone: stay anchored to person silhouette & unconditionally protect skin/face/hands
        pr_f = _normalize_mask_01(request.preserve_mask, h, w)
        pe_f = _normalize_mask_01(request.person_mask, h, w)

        edit_zone = wa_full.copy()
        raw_wa_area = float(np.sum(wa_full))
        if float(pe_f.max()) > 0.1 and raw_wa_area > 1e-4:
            pe_u8 = (pe_f >= 0.5).astype(np.uint8) * 255
            overlap_ratio = float(np.sum(wa_full * (pe_u8 > 0).astype(np.float32))) / raw_wa_area
            if overlap_ratio >= 0.45:
                k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                pe_exp = cv2.GaussianBlur(
                    cv2.dilate(pe_u8, k_exp).astype(np.float32) / 255.0, (9, 9), 0
                )
                edit_zone = edit_zone * pe_exp

        if float(pr_f.max()) > 0.05:
            pr_u8 = (pr_f >= 0.5).astype(np.uint8) * 255
            k_pr = max(3, int(self.config.preserve_mask_dilate_px) | 1)
            pr_u8 = cv2.dilate(pr_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pr, k_pr)))
            pr_soft = cv2.GaussianBlur(pr_u8.astype(np.float32) / 255.0, (7, 7), 1.5)
            edit_zone = edit_zone * (1.0 - pr_soft)

        effective_alpha = np.clip(cv2.GaussianBlur(edit_zone, (5, 5), 1.2), 0.0, 1.0).astype(np.float32)
        a3 = effective_alpha[:, :, None]
        tryon_rgb = np.clip(
            request.person_image.astype(np.float32) * (1.0 - a3) + synth_full * a3,
            0.0,
            255.0,
        ).astype(np.uint8)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        precision_used = "fp16" if (handle.device == "cuda" and handle.use_fp16) else "fp32"

        return TryOnInferenceResult(
            tryon_image=tryon_rgb,
            rendered_layer_rgb=rendered_u8,
            composition_mask=comp_mask_full,
            effective_alpha=effective_alpha,
            model_id=self.model_id,
            device_used=handle.device,
            precision_used=precision_used,
            latency_ms=latency_ms,
            peak_vram_mb=peak_vram_mb,
            fallback_triggered=fallback_triggered,
            metadata={
                "input_size": handle.input_size,
                "param_count": handle.param_count,
                "checkpoint_size_mb": handle.checkpoint_size_mb,
                "best_epoch": handle.best_epoch,
                "training_metrics": handle.training_metrics,
            },
        )

    def unload(self) -> None:
        self._handle = None
        self.manager.unload_all()
        clear_gpu_cache()


_DEFAULT_ENGINE: TryOnRefinerVTONModel | None = None


def run_vton_inference(
    ai_inputs: dict[str, Any] | TryOnInferenceRequest,
    config: ModelConfig = DEFAULT_MODEL_CONFIG,
    device: str | None = None,
) -> TryOnInferenceResult:
    """Unified one-call entry point for 04_Virtual_TryOn (Nabil) and evaluation scripts."""
    global _DEFAULT_ENGINE
    if (
        _DEFAULT_ENGINE is None
        or _DEFAULT_ENGINE.config != config
        or _DEFAULT_ENGINE._requested_device != device
    ):
        if _DEFAULT_ENGINE is not None:
            _DEFAULT_ENGINE.unload()
        _DEFAULT_ENGINE = TryOnRefinerVTONModel(config=config, device=device)

    if isinstance(ai_inputs, TryOnInferenceRequest):
        return _DEFAULT_ENGINE.infer(ai_inputs)
    return _DEFAULT_ENGINE.infer_from_handoff(ai_inputs)
