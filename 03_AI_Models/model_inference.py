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


def _bleed_cloth_edges(rgb: np.ndarray, alpha_01: np.ndarray, radius: int = 4) -> np.ndarray:
    """Extend pure interior garment colors outward over anti-aliased borders (tight ROI, <2 ms)."""
    valid = alpha_01 >= 0.85
    if not np.any(valid) or np.all(valid):
        return rgb
    out = rgb.copy()
    h, w = alpha_01.shape[:2]
    ys, xs = np.where(alpha_01 > 0.02)
    if len(ys) == 0:
        return out
    pad = radius + 2
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    roi_rgb = out[y0:y1, x0:x1].copy()
    mask_u8 = valid[y0:y1, x0:x1].astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(max(1, radius)):
        dil_m = cv2.dilate(mask_u8, kernel, iterations=1)
        ring = (dil_m > 0) & (mask_u8 == 0)
        if not np.any(ring):
            break
        weighted = roi_rgb.astype(np.float32) * mask_u8[:, :, None]
        sum_rgb = cv2.boxFilter(weighted, ddepth=cv2.CV_32F, ksize=(3, 3), normalize=False)
        cnt = cv2.boxFilter(mask_u8.astype(np.float32), ddepth=cv2.CV_32F, ksize=(3, 3), normalize=False)
        filled = np.clip(sum_rgb / np.maximum(cnt, 1.0)[:, :, None], 0.0, 255.0).astype(np.uint8)
        roi_rgb[ring] = filled[ring]
        mask_u8 = dil_m
    out[y0:y1, x0:x1] = roi_rgb
    return out


def _harmonize_room_lighting_lab(
    cloth_rgb: np.ndarray,
    person_rgb: np.ndarray,
    cloth_alpha: np.ndarray,
    person_mask: np.ndarray | None,
    preserve_mask: np.ndarray | None,
) -> np.ndarray:
    """Adapt studio garment brightness & color temperature directly in float32 LAB (avoids extra RGB round-trip)."""
    c_lab = cv2.cvtColor(cloth_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    cloth_bool = cloth_alpha >= 0.5
    if np.count_nonzero(cloth_bool) < 100:
        return c_lab

    # Sample ambient room illumination at 1/4 scale (identical median, 16x faster)
    ref_src = None
    if preserve_mask is not None and np.count_nonzero(preserve_mask >= 128) >= 100:
        ref_src = preserve_mask
    elif person_mask is not None and np.count_nonzero(person_mask >= 128) >= 100:
        ref_src = person_mask
    else:
        return c_lab

    p_small = person_rgb[::4, ::4]
    ref_small = ref_src[::4, ::4] >= 128
    if np.count_nonzero(ref_small) < 8:
        p_small = person_rgb
        ref_small = ref_src >= 128
    p_lab_s = cv2.cvtColor(p_small, cv2.COLOR_RGB2LAB).astype(np.float32)
    vals = p_lab_s[ref_small]

    # Gentle exposure adaptation: shift cloth toward room lighting while keeping crisp whites bright!
    room_l = float(np.median(vals[:, 0]))
    exp_ratio = float(np.clip(room_l / 155.0, 0.78, 1.12))
    bright_w = np.clip((c_lab[:, :, 0] - 175.0) / 55.0, 0.0, 1.0)
    dark_scale = 0.55 + 0.45 * exp_ratio
    bright_scale = max(1.02, 0.86 + 0.16 * exp_ratio)
    exp_scale = dark_scale * (1.0 - bright_w) + bright_scale * bright_w
    c_lab[:, :, 0] = np.clip(c_lab[:, :, 0] * exp_scale, 0.0, 255.0)

    # Subtle ambient color cast transfer (reduced on bright whites so whites stay crisp, never grey/beige)
    room_a = float(np.median(vals[:, 1])) - 128.0
    room_b = float(np.median(vals[:, 2])) - 128.0
    cast_damp = 1.0 - 0.80 * bright_w
    c_lab[:, :, 1] = np.clip(c_lab[:, :, 1] + np.clip(room_a * 0.12, -5.0, 5.0) * cast_damp, 0.0, 255.0)
    c_lab[:, :, 2] = np.clip(c_lab[:, :, 2] + np.clip(room_b * 0.14, -6.0, 6.0) * cast_damp, 0.0, 255.0)

    # Subtle 3D cylindrical torso roll-off (softened on bright whites to keep crisp pure tones)
    col_any = np.any(cloth_bool, axis=0)
    xs_idx = np.flatnonzero(col_any)
    if xs_idx.size >= 2:
        x_min, x_max = float(xs_idx[0]), float(xs_idx[-1])
        half_w = max(12.0, 0.5 * (x_max - x_min))
        cx = 0.5 * (x_min + x_max)
        xs_grid = np.arange(cloth_rgb.shape[1], dtype=np.float32)[None, :]
        norm_x = np.clip((xs_grid - cx) / half_w, -1.0, 1.0)
        cyl_curve = np.sqrt(np.maximum(0.0, 1.0 - 0.65 * norm_x * norm_x))
        cyl_base = 0.88 + 0.12 * cyl_curve
        cyl_white = 0.96 + 0.04 * cyl_curve
        cyl_shade = cyl_base * (1.0 - bright_w) + cyl_white * bright_w
        c_lab[:, :, 0] = np.clip(c_lab[:, :, 0] * cyl_shade, 0.0, 255.0)

    return c_lab


def _apply_worn_collar_and_contact_shadow(
    tryon_rgb: np.ndarray,
    person_rgb: np.ndarray,
    effective_alpha: np.ndarray,
    torso_anchors: dict[str, Any],
    keypoints_resized: dict[str, tuple[float, float]],
    preserve_mask: np.ndarray | None,
    clothing_type: str = "Tops",
) -> tuple[np.ndarray, np.ndarray]:
    """Carve natural U-shaped throat opening for Tops (adults & kids) or waistband shadow for Bottoms."""
    h, w = tryon_rgb.shape[:2]
    out = tryon_rgb.astype(np.float32)
    alpha = effective_alpha.copy()

    if clothing_type == "Bottoms":
        # For pants/jeans/trousers: cast a subtle top-waistband shadow beneath the shirt hem (no neck cutout!)
        cloth_bin = (alpha >= 0.45).astype(np.uint8)
        if np.any(cloth_bin):
            shifted_down = np.zeros_like(cloth_bin)
            shifted_down[4:, :] = cloth_bin[:-4, :]
            top_rim = np.clip(cloth_bin.astype(np.float32) - shifted_down.astype(np.float32), 0.0, 1.0)
            waist_shadow = cv2.GaussianBlur(top_rim, (9, 9), 1.8) * alpha
            out *= (1.0 - 0.22 * waist_shadow[:, :, None])
        return np.clip(out, 0.0, 255.0).astype(np.uint8), alpha.astype(np.float32)

    sh_center = torso_anchors.get("shoulder_center")
    sw = float(torso_anchors.get("shoulder_width_px", 0.0))
    if sh_center is not None and sw >= 16.0:
        cx = int(round(float(sh_center[0])))
        sh_y = float(sh_center[1])
        nose = keypoints_resized.get("nose")
        # Estimate natural chin-to-collarbone throat curve (proportionally scaled for both kids & adults)
        if nose is not None:
            chin_y = float(nose[1]) + 0.44 * max(10.0, sh_y - float(nose[1]))
        else:
            chin_y = sh_y - 0.34 * sw
        collar_bottom_y = sh_y - 0.14 * sw
        neck_rx = max(6, int(round(0.17 * sw)))
        neck_ry = max(5, int(round(max(5.0, collar_bottom_y - chin_y))))

        # 1. Smooth U-shaped neck cutout so the person's real neck/jaw sits IN FRONT of the back collar
        neck_cut = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(
            neck_cut,
            (cx, int(round(chin_y))),
            (neck_rx, neck_ry),
            0.0,
            0.0,
            180.0,
            1.0,
            thickness=-1,
        )
        # Keep cutout strictly inside the upper neckline region where skin/neck belongs
        if preserve_mask is not None and np.any(preserve_mask >= 128):
            dil_k = max(9, min(17, int(round(0.18 * sw)) | 1))
            pr_near = cv2.dilate(
                (preserve_mask >= 128).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)),
            ).astype(np.float32)
            neck_cut = neck_cut * pr_near
        neck_cut_soft = cv2.GaussianBlur(neck_cut, (7, 7), 1.6)
        alpha = np.clip(alpha * (1.0 - neck_cut_soft), 0.0, 1.0)

        # Re-blend real neck pixels cleanly inside the throat opening
        neck_3 = neck_cut_soft[:, :, None]
        out = out * (1.0 - neck_3) + person_rgb.astype(np.float32) * neck_3

        # 2. Subtle 3D collar-rim contact shadow along the curved collar edge
        rim_outer = cv2.dilate(
            (neck_cut >= 0.4).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        ).astype(np.float32)
        rim_ring = np.clip(rim_outer - neck_cut, 0.0, 1.0)
        rim_shadow = cv2.GaussianBlur(rim_ring, (7, 7), 1.5) * alpha
        out *= (1.0 - 0.18 * rim_shadow[:, :, None])

    # 3. Subtle 3px outer garment contact shadow onto the user's torso/pants for grounded 3D depth
    cloth_bin = (alpha >= 0.45).astype(np.uint8)
    if np.any(cloth_bin):
        # Shift garment silhouette 3px downward via O(1) slice to cast natural gravity shadow beneath hem
        shifted = np.zeros_like(cloth_bin)
        shifted[3:, :] = cloth_bin[:-3, :]
        drop_band = np.clip(shifted.astype(np.float32) - cloth_bin.astype(np.float32), 0.0, 1.0)
        drop_shadow = cv2.GaussianBlur(drop_band, (7, 7), 1.5) * (1.0 - alpha)
        if preserve_mask is not None:
            drop_shadow *= (preserve_mask < 128).astype(np.float32)
        out *= (1.0 - 0.20 * drop_shadow[:, :, None])

    return np.clip(out, 0.0, 255.0).astype(np.uint8), alpha.astype(np.float32)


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


def _build_scoped_preserve_u8(
    preserve_mask: np.ndarray | None,
    h: int,
    w: int,
    clothing_type: str,
    torso_anchors: dict[str, Any],
    keypoints_resized: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Keep face/hair/neck + hands (Tops) or face/hands/shoes (Bottoms), letting sleeves/legs cover bare limbs."""
    if preserve_mask is None:
        return np.zeros((h, w), dtype=np.uint8)
    pr_f = _normalize_mask_01(preserve_mask, h, w)
    if float(pr_f.max()) <= 0.05:
        return np.zeros((h, w), dtype=np.uint8)
    pr_u8 = (pr_f >= 0.5).astype(np.uint8) * 255

    sh_c = torso_anchors.get("shoulder_center")
    sw_px = float(torso_anchors.get("shoulder_width_px", 0.0))
    kp_r = keypoints_resized or {}

    if clothing_type != "Bottoms" and sh_c is not None and sw_px >= 16.0:
        keep_pr = np.zeros((h, w), dtype=np.uint8)
        # 1. Head / face / hair / upper neck strictly above collarbone
        head_y_max = int(np.clip(round(float(sh_c[1]) - 0.08 * sw_px), 0, h))
        keep_pr[:head_y_max, :] = 255
        # 2. Protect palms & fingers strictly beyond wrists (never blocking long sleeves on bare forearms)
        hand_r = max(6, int(round(0.18 * sw_px)))
        for side in ("left", "right"):
            wr = kp_r.get(f"{side}_wrist")
            el = kp_r.get(f"{side}_elbow")
            if wr is not None:
                hx, hy = float(wr[0]), float(wr[1])
                if el is not None:
                    vx, vy = hx - float(el[0]), hy - float(el[1])
                    vlen = max(1e-3, float(np.hypot(vx, vy)))
                    hx += (vx / vlen) * (0.55 * hand_r)
                    hy += (vy / vlen) * (0.55 * hand_r)
                cv2.circle(keep_pr, (int(round(hx)), int(round(hy))), hand_r, 255, thickness=-1)
        return cv2.bitwise_and(pr_u8, keep_pr)

    if clothing_type == "Bottoms":
        hip_c = torso_anchors.get("hip_center")
        if hip_c is not None and sw_px >= 16.0:
            keep_pr = np.zeros((h, w), dtype=np.uint8)
            keep_pr[: int(np.clip(round(float(hip_c[1]) + 0.05 * sw_px), 0, h)), :] = 255
            hand_r = max(6, int(round(0.20 * sw_px)))
            for side in ("left", "right"):
                wr = kp_r.get(f"{side}_wrist")
                el = kp_r.get(f"{side}_elbow")
                if wr is not None:
                    hx, hy = float(wr[0]), float(wr[1])
                    if el is not None:
                        vx, vy = hx - float(el[0]), hy - float(el[1])
                        vlen = max(1e-3, float(np.hypot(vx, vy)))
                        hx += (vx / vlen) * (0.45 * hand_r)
                        hy += (vy / vlen) * (0.45 * hand_r)
                    cv2.circle(keep_pr, (int(round(hx)), int(round(hy))), hand_r, 255, thickness=-1)
            ankles = [kp_r[k][1] for k in ("left_ankle", "right_ankle") if k in kp_r]
            if ankles:
                shoe_y = int(np.clip(round(min(ankles) - 0.04 * sw_px), 0, h))
                keep_pr[shoe_y:, :] = 255
            return cv2.bitwise_and(pr_u8, keep_pr)

    return pr_u8


def pack_refiner_tensors(
    request: TryOnInferenceRequest,
    input_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack standardized TryOnInferenceRequest into 10-channel input `(10, S, S)` + `(wp_01, wp_a)`."""
    s = int(input_size)
    h0, w0 = request.person_image.shape[:2]
    clothing_type = str(request.garment_metadata.get("clothing_type", "Tops") or "Tops")

    # Use scoped preserve mask (excluding bare forearms/shins) so UNet generates uniform long sleeves/legs!
    scoped_pr_full = _build_scoped_preserve_u8(
        request.preserve_mask,
        h0,
        w0,
        clothing_type=clothing_type,
        torso_anchors=request.torso_anchors,
        keypoints_resized=request.keypoints_resized,
    )

    ag_rgb = cv2.resize(request.agnostic_image, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    wp_rgb = cv2.resize(request.aligned_garment_rgb, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    wp_a = _normalize_mask_01(request.aligned_garment_alpha, s, s)
    ag_m = _normalize_mask_01(request.clothing_mask, s, s)
    pr_m = _normalize_mask_01(scoped_pr_full, s, s)
    pe_m = _normalize_mask_01(request.person_mask, s, s)

    # Extend neutral gray agnostic fill across the entire new garment footprint (excluding face/neck/hands)
    # so short-sleeve -> long-sleeve transitions NEVER create a two-tone brightness step at the bicep!
    extra_cover = np.clip(wp_a * (1.0 - pr_m), 0.0, 1.0)
    ag_union = np.maximum(ag_m, extra_cover)
    fill_w = np.clip(extra_cover * (1.0 - ag_m), 0.0, 1.0)[:, :, None]
    ag_rgb = ag_rgb * (1.0 - fill_w) + 0.5 * fill_w

    ag_norm = ag_rgb.transpose(2, 0, 1) * 2.0 - 1.0
    wp_norm = wp_rgb.transpose(2, 0, 1) * 2.0 - 1.0
    wp_01 = wp_rgb.transpose(2, 0, 1)

    x = np.concatenate(
        [
            ag_norm,
            wp_norm,
            wp_a[None, :, :],
            ag_union[None, :, :],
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

        # High-Resolution Color-Fidelity Fusion in CIE LAB space (Zero White-Halo Pipeline):
        # 1. Start from straight garment RGB + outward edge color bleed so feathered borders never pull white.
        # 2. Harmonize ambient room exposure/warmth & 3D cylindrical torso shading.
        # 3. Transfer learned neural fold luminance from `rendered_u8` while keeping true cloth hue.
        wa_full = _normalize_mask_01(request.aligned_garment_alpha, h, w)
        if request.aligned_garment_rgba is not None and request.aligned_garment_rgba.shape[2] == 4:
            wp_src = request.aligned_garment_rgba[:, :, :3]
        else:
            wp_src = request.aligned_garment_rgb
        if wp_src.shape[:2] != (h, w):
            wp_src = cv2.resize(wp_src, (w, h), interpolation=cv2.INTER_LINEAR)

        wp_clean = _bleed_cloth_edges(wp_src, wa_full, radius=2)
        wp_lab = _harmonize_room_lighting_lab(
            wp_clean,
            request.person_image,
            wa_full,
            person_mask=request.person_mask,
            preserve_mask=request.preserve_mask,
        )

        rd_lab = cv2.cvtColor(rendered_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        white_prot = np.clip((wp_lab[:, :, 0] - 175.0) / 55.0, 0.0, 1.0)
        l_floor = 0.80 + 0.18 * white_prot
        l_ratio = np.maximum(
            l_floor,
            np.clip((rd_lab[:, :, 0] + 20.0) / (wp_lab[:, :, 0] + 20.0), 0.80, 1.16),
        )
        l_ratio = cv2.GaussianBlur(l_ratio, (9, 9), 0)

        w_shade = float(np.clip(self.config.shading_blend_weight, 0.0, 1.0))
        wp_lab[:, :, 0] = np.clip(
            wp_lab[:, :, 0] * ((1.0 - w_shade) + w_shade * l_ratio),
            0.0,
            255.0,
        )
        shaded_warped = cv2.cvtColor(wp_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

        clothing_type = str(request.garment_metadata.get("clothing_type", "Tops") or "Tops")

        # Keep sharp true-color cloth right up to the border (and preserve pure whites cleanly)
        min_fid = np.maximum(
            float(self.config.core_texture_fidelity),
            np.maximum(0.90 if clothing_type == "Bottoms" else 0.0, 0.95 * white_prot),
        )
        fidelity_mask = np.clip(
            np.maximum(comp_mask_full, min_fid),
            0.0,
            1.0,
        )
        cm3 = fidelity_mask[:, :, None]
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
                k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                pe_exp = cv2.GaussianBlur(
                    cv2.dilate(pe_u8, k_exp).astype(np.float32) / 255.0, (7, 7), 0
                )
                edit_zone = edit_zone * pe_exp

        pr_u8 = _build_scoped_preserve_u8(
            request.preserve_mask,
            h,
            w,
            clothing_type=clothing_type,
            torso_anchors=request.torso_anchors,
            keypoints_resized=request.keypoints_resized,
        )
        if np.any(pr_u8):
            k_pr = max(3, min(3, int(self.config.preserve_mask_dilate_px)) | 1)
            pr_u8 = cv2.dilate(pr_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pr, k_pr)))
            pr_soft = cv2.GaussianBlur(pr_u8.astype(np.float32) / 255.0, (5, 5), 1.0)
            edit_zone = edit_zone * (1.0 - pr_soft)

        # For Bottoms (pants/jeans), keep waistband cleanly below shirt hem & never climb onto stomach/chest
        waist_cut = 0
        if clothing_type == "Bottoms":
            hip_c = request.torso_anchors.get("hip_center")
            th_px = float(request.torso_anchors.get("torso_height_px", 0.0))
            if hip_c is not None and th_px > 20.0:
                waist_cut = max(0, int(round(float(hip_c[1]) - 0.05 * th_px)))
            if request.clothing_mask is not None:
                cm_ys = np.where(request.clothing_mask >= 128)[0]
                if len(cm_ys) >= 40:
                    cand_cut = max(0, int(np.percentile(cm_ys, 2)) - 2)
                    if hip_c is not None and th_px > 20.0:
                        lo_b = int(round(float(hip_c[1]) - 0.08 * th_px))
                        hi_b = int(round(float(hip_c[1]) + 0.28 * th_px))
                        waist_cut = int(np.clip(cand_cut, max(0, lo_b), max(0, hi_b)))
                    else:
                        waist_cut = cand_cut
            if waist_cut > 4:
                fade = np.ones((h, 1), dtype=np.float32)
                fade[: max(0, waist_cut - 3), 0] = 0.0
                band_end = min(h, waist_cut + 3)
                band_start = max(0, waist_cut - 3)
                if band_end > band_start:
                    fade[band_start:band_end, 0] = np.linspace(0.0, 1.0, band_end - band_start, dtype=np.float32)
                edit_zone = edit_zone * fade

        # Feather gently without ever expanding beyond the true garment alpha footprint (zero halo!)
        effective_alpha = np.minimum(
            np.clip(cv2.GaussianBlur(edit_zone, (3, 3), 0.8), 0.0, 1.0),
            wa_full,
        ).astype(np.float32)

        # Cleanly erase small protruding old-garment edges (e.g. baggy shirt wings OR wide old pant cuffs)
        # sticking out outside the new fitted garment without ever touching face, neck, hands, or shoes!
        base_person = request.person_image
        if request.clothing_mask is not None:
            cm_bin = request.clothing_mask >= 128
            if clothing_type == "Bottoms" and waist_cut > 4:
                cm_bin = cm_bin.copy()
                cm_bin[: waist_cut + 4, :] = False
            elif clothing_type == "Dresses":
                # Keep exposed trousers/legs cleanly untouched below the dress hem!
                wa_ys_all = np.where(wa_full >= 0.25)[0]
                if len(wa_ys_all):
                    garment_bot_y = int(wa_ys_all.max())
                    cm_bin = cm_bin.copy()
                    cm_bin[min(h, garment_bot_y + 4) :, :] = False
            cm_area = int(np.count_nonzero(cm_bin))
            if cm_area >= 400:
                leftover = cm_bin & (effective_alpha < 0.15) & (pr_u8 == 0)
                if request.preserve_mask is not None:
                    leftover = leftover & (request.preserve_mask < 128)
                lo_area = int(np.count_nonzero(leftover))
                if clothing_type == "Dresses":
                    max_lo = int(0.78 * cm_area)
                elif clothing_type == "Bottoms":
                    max_lo = int(0.45 * cm_area)
                else:
                    max_lo = int(0.65 * cm_area)
                if 20 <= lo_area <= max_lo:
                    lo_u8 = leftover.astype(np.uint8) * 255
                    lo_u8 = cv2.dilate(lo_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                    if clothing_type == "Bottoms" and waist_cut > 4:
                        lo_u8[: waist_cut + 4, :] = 0
                    elif clothing_type == "Dresses":
                        wa_ys_all = np.where(wa_full >= 0.25)[0]
                        if len(wa_ys_all):
                            lo_u8[min(h, int(wa_ys_all.max()) + 4) :, :] = 0
                    if request.preserve_mask is not None:
                        lo_u8[request.preserve_mask >= 128] = 0
                    lo_u8[effective_alpha >= 0.45] = 0
                    if np.any(lo_u8):
                        ys_l, xs_l = np.where(lo_u8 > 0)
                        py0, py1 = max(0, int(ys_l.min()) - 14), min(h, int(ys_l.max()) + 15)
                        px0, px1 = max(0, int(xs_l.min()) - 14), min(w, int(xs_l.max()) + 15)
                        base_person = request.person_image.copy()
                        # Erase cleanly using side-specific background wall & waist jeans tone (never white bar across waist!)
                        inpaint_src = request.person_image.copy()
                        clean_bg_m = (pe_f[py0:py1, px0:px1] < 0.35) & (~cm_bin[py0:py1, px0:px1])
                        bg_med = None
                        waist_med = None
                        sh_c = request.torso_anchors.get("shoulder_center")
                        hip_c = request.torso_anchors.get("hip_center")
                        th_px = float(request.torso_anchors.get("torso_height_px", 0.0))
                        sw_px = float(request.torso_anchors.get("shoulder_width_px", 0.0))
                        if np.count_nonzero(clean_bg_m) >= 30:
                            bg_med = np.median(inpaint_src[py0:py1, px0:px1][clean_bg_m], axis=0).astype(np.uint8)
                            hide_old = cm_bin[py0:py1, px0:px1] & (lo_u8[py0:py1, px0:px1] == 0)
                            inpaint_src[py0:py1, px0:px1][hide_old] = bg_med

                            if clothing_type == "Tops" and sh_c is not None and hip_c is not None and th_px > 20.0:
                                cx_i = int(round(float(hip_c[0])))
                                waist_w_i = max(12, int(round(0.45 * max(sw_px, 20.0))))
                                wx0 = max(px0, cx_i - waist_w_i)
                                wx1 = min(px1, cx_i + waist_w_i)
                                cm_ys_all = np.where(cm_bin)[0]
                                cm_bot_y = int(cm_ys_all.max()) if len(cm_ys_all) else int(round(float(hip_c[1])))
                                below_y0 = min(h - 1, cm_bot_y + 2)
                                below_y1 = min(h, below_y0 + 18)
                                if below_y1 > below_y0 and wx1 > wx0:
                                    pants_band = request.person_image[below_y0:below_y1, wx0:wx1]
                                    if pants_band.size >= 30:
                                        waist_med = np.median(pants_band.reshape(-1, 3), axis=0).astype(np.uint8)
                                        w_y_cut = max(py0, int(round(float(hip_c[1]) - 0.28 * th_px)))
                                        sub_hide = hide_old[max(0, w_y_cut - py0) :, max(0, wx0 - px0) : max(0, wx1 - px0)]
                                        patch = inpaint_src[max(py0, w_y_cut) : py1, max(px0, wx0) : min(px1, wx1)]
                                        if patch.shape[:2] == sub_hide.shape[:2]:
                                            patch[sub_hide] = waist_med

                        base_person[py0:py1, px0:px1] = cv2.inpaint(
                            inpaint_src[py0:py1, px0:px1],
                            lo_u8[py0:py1, px0:px1],
                            inpaintRadius=5,
                            flags=cv2.INPAINT_TELEA,
                        )
                        if bg_med is not None and sh_c is not None and hip_c is not None:
                            yy_p = np.arange(py0, py1)[:, None]
                            xx_p = np.arange(px0, px1)[None, :]
                            cx_ref = float(hip_c[0])
                            torso_half = 0.50 * max(sw_px, 20.0)
                            wing_m = (lo_u8[py0:py1, px0:px1] > 0) & (yy_p <= int(round(float(hip_c[1]) - 4)))
                            if clothing_type in {"Tops", "Dresses"}:
                                # Keep wing wall fill outside the center waist column (never over stomach!)
                                wing_m = wing_m & (np.abs(xx_p - cx_ref) > torso_half)
                            if np.any(wing_m):
                                # Match left & right studio lighting gradients separately so wings blend invisibly
                                bg_field = np.broadcast_to(bg_med.astype(np.float32), (py1 - py0, px1 - px0, 3)).copy()
                                mid_col = max(1, min(px1 - px0 - 1, int(round(cx_ref - px0))))
                                left_bg = clean_bg_m[:, :mid_col]
                                right_bg = clean_bg_m[:, mid_col:]
                                if np.count_nonzero(left_bg) >= 15:
                                    l_c = np.median(request.person_image[py0:py1, px0 : px0 + mid_col][left_bg], axis=0)
                                    bg_field[:, :mid_col] = l_c.astype(np.float32)
                                if np.count_nonzero(right_bg) >= 15:
                                    r_c = np.median(request.person_image[py0:py1, px0 + mid_col : px1][right_bg], axis=0)
                                    bg_field[:, mid_col:] = r_c.astype(np.float32)
                                w_blur = cv2.GaussianBlur(wing_m.astype(np.float32), (5, 5), 0.9)[:, :, None]
                                base_person[py0:py1, px0:px1] = np.clip(
                                    base_person[py0:py1, px0:px1].astype(np.float32) * (1.0 - 0.80 * w_blur)
                                    + bg_field * (0.80 * w_blur),
                                    0,
                                    255,
                                ).astype(np.uint8)
                            # Below cropped hem inside central torso column: blend toward lower pants/waist cleanly
                            if waist_med is not None and clothing_type == "Tops":
                                waist_gap_m = (
                                    (lo_u8[py0:py1, px0:px1] > 0)
                                    & (yy_p >= int(round(float(hip_c[1]) - 0.28 * max(th_px, 20.0))))
                                    & (np.abs(xx_p - cx_ref) <= torso_half)
                                )
                                if np.any(waist_gap_m):
                                    g_blur = cv2.GaussianBlur(waist_gap_m.astype(np.float32), (5, 5), 0.9)[:, :, None]
                                    base_person[py0:py1, px0:px1] = np.clip(
                                        base_person[py0:py1, px0:px1].astype(np.float32) * (1.0 - 0.72 * g_blur)
                                        + waist_med.astype(np.float32)[None, None, :] * (0.72 * g_blur),
                                        0,
                                        255,
                                    ).astype(np.uint8)
                        lo_soft = np.clip(cv2.GaussianBlur(lo_u8.astype(np.float32) / 255.0, (5, 5), 0.9) * 1.15, 0.0, 1.0)
                        effective_alpha = np.maximum(effective_alpha, lo_soft).astype(np.float32)

        a3 = np.minimum(effective_alpha, wa_full)[:, :, None]
        tryon_rgb = np.clip(
            base_person.astype(np.float32) * (1.0 - a3) + synth_full * a3,
            0.0,
            255.0,
        ).astype(np.uint8)
        tryon_rgb, effective_alpha = _apply_worn_collar_and_contact_shadow(
            tryon_rgb=tryon_rgb,
            person_rgb=request.person_image,
            effective_alpha=effective_alpha,
            torso_anchors=request.torso_anchors,
            keypoints_resized=request.keypoints_resized,
            preserve_mask=request.preserve_mask,
            clothing_type=clothing_type,
        )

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
