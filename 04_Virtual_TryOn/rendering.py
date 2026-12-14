"""Garment rendering, fabric detail refinement, and fast geometric fallback for 04_Virtual_TryOn."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

try:
    from .ai_handoff import AIModelInputBundle
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from ai_handoff import AIModelInputBundle
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


@dataclass
class RenderedTryOnLayer:
    """Rendered try-on frame & effective edit mask in working canvas coordinates (RGB)."""

    rendered_rgb: np.ndarray  # uint8 (H, W, 3) RGB
    effective_alpha: np.ndarray  # float32 (H, W) in [0.0, 1.0]
    mode_used: str  # "ai_neural" | "geometric_fast" | "outfit_layered"
    clothing_type: str
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _bleed_rgb_borders(rgb: np.ndarray, alpha_01: np.ndarray, radius: int = 2) -> np.ndarray:
    """Extend solid interior garment color outward by a few pixels to eliminate anti-aliased edge halos."""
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
        dil = cv2.dilate(mask_u8, kernel, iterations=1)
        ring = (dil > 0) & (mask_u8 == 0)
        if not np.any(ring):
            break
        weighted = roi_rgb.astype(np.float32) * mask_u8[:, :, None]
        sum_rgb = cv2.boxFilter(weighted, ddepth=cv2.CV_32F, ksize=(3, 3), normalize=False)
        cnt = cv2.boxFilter(mask_u8.astype(np.float32), ddepth=cv2.CV_32F, ksize=(3, 3), normalize=False)
        filled = np.clip(sum_rgb / np.maximum(cnt, 1.0)[:, :, None], 0.0, 255.0).astype(np.uint8)
        roi_rgb[ring] = filled[ring]
        mask_u8 = dil
    out[y0:y1, x0:x1] = roi_rgb
    return out


def _apply_fabric_crispness(
    image_rgb: np.ndarray,
    alpha_01: np.ndarray,
    amount: float = 0.22,
) -> np.ndarray:
    """Restore crisp knit/weave micro-texture strictly inside the garment alpha footprint."""
    if amount <= 1e-3 or not np.any(alpha_01 > 0.1):
        return image_rgb
    h, w = image_rgb.shape[:2]
    ys, xs = np.where(alpha_01 > 0.1)
    y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 5)

    out = image_rgb.copy()
    roi = image_rgb[y0:y1, x0:x1].astype(np.float32)
    blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=1.1)
    sharpened = np.clip(roi + amount * (roi - blurred), 0.0, 255.0)
    # Only sharpen solidly covered interior cloth (avoid amplifying border anti-aliasing)
    core_w = np.clip((alpha_01[y0:y1, x0:x1] - 0.35) / 0.55, 0.0, 1.0)[:, :, None]
    out[y0:y1, x0:x1] = np.clip(roi * (1.0 - core_w) + sharpened * core_w, 0.0, 255.0).astype(np.uint8)
    return out


def _harmonize_geometric_lighting(
    cloth_rgb: np.ndarray,
    person_rgb: np.ndarray,
    alpha_01: np.ndarray,
    preserve_mask: np.ndarray | None,
    person_mask: np.ndarray | None,
) -> np.ndarray:
    """Adapt flat studio cloth exposure & cylindrical 3D depth to match the live room."""
    cloth_bool = alpha_01 >= 0.5
    if np.count_nonzero(cloth_bool) < 80:
        return cloth_rgb

    c_lab = cv2.cvtColor(cloth_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_src = None
    if preserve_mask is not None and np.count_nonzero(preserve_mask >= 128) >= 80:
        ref_src = preserve_mask
    elif person_mask is not None and np.count_nonzero(person_mask >= 128) >= 80:
        ref_src = person_mask

    bright_w = np.clip((c_lab[:, :, 0] - 175.0) / 55.0, 0.0, 1.0)
    if ref_src is not None:
        p_s = person_rgb[::4, ::4]
        r_s = ref_src[::4, ::4] >= 128
        if np.count_nonzero(r_s) >= 8:
            p_lab = cv2.cvtColor(p_s, cv2.COLOR_RGB2LAB).astype(np.float32)
            vals = p_lab[r_s]
            room_l = float(np.median(vals[:, 0]))
            exp_ratio = float(np.clip(room_l / 155.0, 0.78, 1.12))
            dark_scale = 0.55 + 0.45 * exp_ratio
            bright_scale = max(1.02, 0.86 + 0.16 * exp_ratio)
            c_lab[:, :, 0] = np.clip(
                c_lab[:, :, 0] * (dark_scale * (1.0 - bright_w) + bright_scale * bright_w),
                0.0,
                255.0,
            )
            room_a = float(np.median(vals[:, 1])) - 128.0
            room_b = float(np.median(vals[:, 2])) - 128.0
            cast_damp = 1.0 - 0.80 * bright_w
            c_lab[:, :, 1] = np.clip(c_lab[:, :, 1] + np.clip(room_a * 0.12, -5.0, 5.0) * cast_damp, 0.0, 255.0)
            c_lab[:, :, 2] = np.clip(c_lab[:, :, 2] + np.clip(room_b * 0.14, -6.0, 6.0) * cast_damp, 0.0, 255.0)

    col_any = np.any(cloth_bool, axis=0)
    xs_idx = np.flatnonzero(col_any)
    if xs_idx.size >= 2:
        x_min, x_max = float(xs_idx[0]), float(xs_idx[-1])
        half_w = max(12.0, 0.5 * (x_max - x_min))
        cx = 0.5 * (x_min + x_max)
        xs_grid = np.arange(cloth_rgb.shape[1], dtype=np.float32)[None, :]
        norm_x = np.clip((xs_grid - cx) / half_w, -1.0, 1.0)
        cyl_curve = np.sqrt(np.maximum(0.0, 1.0 - 0.65 * norm_x * norm_x))
        cyl_shade = (0.87 + 0.13 * cyl_curve) * (1.0 - bright_w) + (0.96 + 0.04 * cyl_curve) * bright_w
        c_lab[:, :, 0] = np.clip(c_lab[:, :, 0] * cyl_shade, 0.0, 255.0)

    return cv2.cvtColor(c_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _apply_depth_and_neckline(
    rendered_rgb: np.ndarray,
    person_rgb: np.ndarray,
    alpha: np.ndarray,
    torso_anchors: dict[str, Any],
    keypoints_resized: dict[str, tuple[float, float]],
    preserve_mask: np.ndarray | None,
    clothing_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply natural U-shaped worn collar + 3D contact shadow (Tops) or waistband shadow (Bottoms)."""
    h, w = rendered_rgb.shape[:2]
    out = rendered_rgb.astype(np.float32)
    eff_a = alpha.copy()

    if clothing_type == "Bottoms":
        cloth_bin = (eff_a >= 0.45).astype(np.uint8)
        if np.any(cloth_bin):
            shifted = np.zeros_like(cloth_bin)
            shifted[4:, :] = cloth_bin[:-4, :]
            top_rim = np.clip(cloth_bin.astype(np.float32) - shifted.astype(np.float32), 0.0, 1.0)
            waist_shadow = cv2.GaussianBlur(top_rim, (9, 9), 1.8) * eff_a
            out *= (1.0 - 0.22 * waist_shadow[:, :, None])
        return np.clip(out, 0.0, 255.0).astype(np.uint8), eff_a.astype(np.float32)

    sh_center = torso_anchors.get("shoulder_center")
    sw = float(torso_anchors.get("shoulder_width_px", 0.0))
    if sh_center is not None and sw >= 16.0:
        cx = int(round(float(sh_center[0])))
        sh_y = float(sh_center[1])
        nose = keypoints_resized.get("nose")
        chin_y = (
            float(nose[1]) + 0.44 * max(10.0, sh_y - float(nose[1]))
            if nose is not None
            else sh_y - 0.34 * sw
        )
        collar_bottom_y = sh_y - 0.14 * sw
        neck_rx = max(6, int(round(0.20 * sw)))
        neck_ry = max(5, int(round(max(5.0, collar_bottom_y - chin_y))))

        neck_cut = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(neck_cut, (cx, int(round(chin_y))), (neck_rx, neck_ry), 0.0, 0.0, 180.0, 1.0, thickness=-1)
        if preserve_mask is not None and np.any(preserve_mask >= 128):
            dil_k = max(9, min(17, int(round(0.18 * sw)) | 1))
            pr_near = cv2.dilate(
                (preserve_mask >= 128).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)),
            ).astype(np.float32)
            neck_cut *= pr_near
        neck_soft = cv2.GaussianBlur(neck_cut, (7, 7), 1.6)
        eff_a = np.clip(eff_a * (1.0 - neck_soft), 0.0, 1.0)
        n3 = neck_soft[:, :, None]
        out = out * (1.0 - n3) + person_rgb.astype(np.float32) * n3

        rim_outer = cv2.dilate(
            (neck_cut >= 0.4).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        ).astype(np.float32)
        rim_shadow = cv2.GaussianBlur(np.clip(rim_outer - neck_cut, 0.0, 1.0), (7, 7), 1.5) * eff_a
        out *= (1.0 - 0.18 * rim_shadow[:, :, None])

    cloth_bin = (eff_a >= 0.45).astype(np.uint8)
    if np.any(cloth_bin):
        shifted = np.zeros_like(cloth_bin)
        shifted[3:, :] = cloth_bin[:-3, :]
        drop_band = np.clip(shifted.astype(np.float32) - cloth_bin.astype(np.float32), 0.0, 1.0)
        drop_shadow = cv2.GaussianBlur(drop_band, (7, 7), 1.5) * (1.0 - eff_a)
        if preserve_mask is not None:
            drop_shadow *= (preserve_mask < 128).astype(np.float32)
        out *= (1.0 - 0.20 * drop_shadow[:, :, None])

    return np.clip(out, 0.0, 255.0).astype(np.uint8), eff_a.astype(np.float32)


class GarmentRenderer:
    """Finalizes neural AI try-on layers or renders ultra-fast geometric fallback try-on layers."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config

    def refine_ai_output(
        self,
        ai_result: Any,
        bundle: AIModelInputBundle,
    ) -> RenderedTryOnLayer:
        """Apply crisp fabric-texture restoration strictly inside the neural AI garment footprint."""
        t0 = time.perf_counter()
        clothing_type = str(bundle.garment_metadata.get("clothing_type", "Tops") or "Tops")
        tryon_rgb = ai_result.tryon_image
        eff_alpha = ai_result.effective_alpha.astype(np.float32)

        refined_rgb = _apply_fabric_crispness(
            tryon_rgb,
            eff_alpha,
            amount=self.config.render_unsharp_amount,
        )
        return RenderedTryOnLayer(
            rendered_rgb=refined_rgb,
            effective_alpha=eff_alpha,
            mode_used="ai_neural",
            clothing_type=clothing_type,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata={
                "model_id": getattr(ai_result, "model_id", "tryon_refiner"),
                "device_used": getattr(ai_result, "device_used", "unknown"),
                "precision_used": getattr(ai_result, "precision_used", "fp32"),
                "ai_latency_ms": float(getattr(ai_result, "latency_ms", 0.0)),
                "peak_vram_mb": float(getattr(ai_result, "peak_vram_mb", 0.0)),
            },
        )

    def render_geometric_fallback(
        self,
        bundle: AIModelInputBundle,
    ) -> RenderedTryOnLayer:
        """Ultra-fast CPU geometric try-on renderer with lighting harmony, skin protection, and 3D collar."""
        t0 = time.perf_counter()
        person_rgb = bundle.person_image
        if person_rgb is None:
            raise ValueError("AIModelInputBundle must include person_image for geometric rendering.")

        h, w = person_rgb.shape[:2]
        clothing_type = str(bundle.garment_metadata.get("clothing_type", "Tops") or "Tops")
        wa_full = bundle.aligned_garment_alpha.astype(np.float32)
        if wa_full.shape[:2] != (h, w):
            wa_full = cv2.resize(wa_full, (w, h), interpolation=cv2.INTER_LINEAR)
        wa_full = np.clip(wa_full, 0.0, 1.0)

        wp_src = bundle.aligned_garment_rgba[:, :, :3]
        if wp_src.shape[:2] != (h, w):
            wp_src = cv2.resize(wp_src, (w, h), interpolation=cv2.INTER_LINEAR)

        wp_clean = _bleed_rgb_borders(wp_src, wa_full, radius=2)
        wp_lit = _harmonize_geometric_lighting(
            wp_clean,
            person_rgb,
            wa_full,
            preserve_mask=bundle.preserve_mask,
            person_mask=bundle.person_mask,
        )

        edit_zone = wa_full.copy()
        if bundle.person_mask is not None and np.any(bundle.person_mask >= 128):
            pe_u8 = (bundle.person_mask >= 128).astype(np.uint8) * 255
            if pe_u8.shape[:2] != (h, w):
                pe_u8 = cv2.resize(pe_u8, (w, h), interpolation=cv2.INTER_NEAREST)
            raw_area = float(np.sum(wa_full))
            if raw_area > 1e-4 and (float(np.sum(wa_full * (pe_u8 > 0))) / raw_area) >= 0.45:
                k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                pe_exp = cv2.GaussianBlur(cv2.dilate(pe_u8, k_exp).astype(np.float32) / 255.0, (7, 7), 0)
                edit_zone *= pe_exp

        pr_u8 = np.zeros((h, w), dtype=np.uint8)
        if bundle.preserve_mask is not None and np.any(bundle.preserve_mask >= 128):
            pr_raw = (bundle.preserve_mask >= 128).astype(np.uint8) * 255
            if pr_raw.shape[:2] != (h, w):
                pr_raw = cv2.resize(pr_raw, (w, h), interpolation=cv2.INTER_NEAREST)
            sh_c = bundle.torso_anchors.get("shoulder_center")
            sw_px = float(bundle.torso_anchors.get("shoulder_width_px", 0.0))
            if clothing_type != "Bottoms" and sh_c is not None and sw_px >= 16.0:
                keep_pr = np.zeros((h, w), dtype=np.uint8)
                keep_pr[: int(np.clip(round(float(sh_c[1]) - 0.08 * sw_px), 0, h)), :] = 255
                hand_r = max(6, int(round(0.18 * sw_px)))
                for side in ("left", "right"):
                    wr = bundle.keypoints_resized.get(f"{side}_wrist")
                    el = bundle.keypoints_resized.get(f"{side}_elbow")
                    if wr is not None:
                        hx, hy = float(wr[0]), float(wr[1])
                        if el is not None:
                            vx, vy = hx - float(el[0]), hy - float(el[1])
                            vlen = max(1e-3, float(np.hypot(vx, vy)))
                            hx += (vx / vlen) * (0.55 * hand_r)
                            hy += (vy / vlen) * (0.55 * hand_r)
                        cv2.circle(keep_pr, (int(round(hx)), int(round(hy))), hand_r, 255, thickness=-1)
                pr_u8 = cv2.bitwise_and(pr_raw, keep_pr)
            elif clothing_type == "Bottoms":
                hip_c = bundle.torso_anchors.get("hip_center")
                if hip_c is not None and sw_px >= 16.0:
                    keep_pr = np.zeros((h, w), dtype=np.uint8)
                    keep_pr[: int(np.clip(round(float(hip_c[1]) + 0.05 * sw_px), 0, h)), :] = 255
                    hand_r = max(6, int(round(0.20 * sw_px)))
                    for side in ("left", "right"):
                        wr = bundle.keypoints_resized.get(f"{side}_wrist")
                        el = bundle.keypoints_resized.get(f"{side}_elbow")
                        if wr is not None:
                            hx, hy = float(wr[0]), float(wr[1])
                            if el is not None:
                                vx, vy = hx - float(el[0]), hy - float(el[1])
                                vlen = max(1e-3, float(np.hypot(vx, vy)))
                                hx += (vx / vlen) * (0.45 * hand_r)
                                hy += (vy / vlen) * (0.45 * hand_r)
                            cv2.circle(keep_pr, (int(round(hx)), int(round(hy))), hand_r, 255, thickness=-1)
                    ankles = [bundle.keypoints_resized[k][1] for k in ("left_ankle", "right_ankle") if k in bundle.keypoints_resized]
                    if ankles:
                        keep_pr[int(np.clip(round(min(ankles) - 0.04 * sw_px), 0, h)) :, :] = 255
                    pr_u8 = cv2.bitwise_and(pr_raw, keep_pr)
                else:
                    pr_u8 = pr_raw
            else:
                pr_u8 = pr_raw
            pr_soft = cv2.GaussianBlur(pr_u8.astype(np.float32) / 255.0, (5, 5), 1.0)
            edit_zone *= (1.0 - pr_soft)

        waist_cut = 0
        if clothing_type == "Bottoms":
            hip_c = bundle.torso_anchors.get("hip_center")
            th_px = float(bundle.torso_anchors.get("torso_height_px", 0.0))
            if hip_c is not None and th_px > 20.0:
                waist_cut = max(0, int(round(float(hip_c[1]) - 0.05 * th_px)))
            if bundle.clothing_mask is not None:
                cm_ys = np.where(bundle.clothing_mask >= 128)[0]
                if len(cm_ys) >= 40:
                    cand_cut = max(0, int(np.percentile(cm_ys, 2)) - 2)
                    if hip_c is not None and th_px > 20.0:
                        waist_cut = int(
                            np.clip(
                                cand_cut,
                                max(0, int(round(float(hip_c[1]) - 0.08 * th_px))),
                                max(0, int(round(float(hip_c[1]) + 0.28 * th_px))),
                            )
                        )
                    else:
                        waist_cut = cand_cut
            if waist_cut > 4:
                fade = np.ones((h, 1), dtype=np.float32)
                fade[: max(0, waist_cut - 3), 0] = 0.0
                b0, b1 = max(0, waist_cut - 3), min(h, waist_cut + 3)
                if b1 > b0:
                    fade[b0:b1, 0] = np.linspace(0.0, 1.0, b1 - b0, dtype=np.float32)
                edit_zone *= fade

        eff_alpha = np.minimum(
            np.clip(cv2.GaussianBlur(edit_zone, (3, 3), 0.8), 0.0, 1.0),
            wa_full,
        ).astype(np.float32)

        base_person = person_rgb
        if bundle.clothing_mask is not None:
            cm_bin = bundle.clothing_mask >= 128
            if clothing_type == "Bottoms" and waist_cut > 4:
                cm_bin = cm_bin.copy()
                cm_bin[: waist_cut + 4, :] = False
            elif clothing_type == "Dresses":
                wa_ys_all = np.where(wa_full >= 0.25)[0]
                if len(wa_ys_all):
                    cm_bin = cm_bin.copy()
                    cm_bin[min(h, int(wa_ys_all.max()) + 4) :, :] = False
            cm_area = int(np.count_nonzero(cm_bin))
            if cm_area >= 400:
                leftover = cm_bin & (eff_alpha < 0.15) & (pr_u8 == 0)
                if bundle.preserve_mask is not None:
                    leftover = leftover & (bundle.preserve_mask < 128)
                lo_area = int(np.count_nonzero(leftover))
                if clothing_type == "Dresses":
                    max_lo = int(0.78 * cm_area)
                elif clothing_type == "Bottoms":
                    max_lo = int(0.45 * cm_area)
                else:
                    max_lo = int(0.65 * cm_area)
                if 20 <= lo_area <= max_lo:
                    lo_u8 = leftover.astype(np.uint8) * 255
                    lo_u8 = cv2.dilate(lo_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                    if clothing_type == "Bottoms" and waist_cut > 4:
                        lo_u8[: waist_cut + 4, :] = 0
                    elif clothing_type == "Dresses":
                        wa_ys_all = np.where(wa_full >= 0.25)[0]
                        if len(wa_ys_all):
                            lo_u8[min(h, int(wa_ys_all.max()) + 4) :, :] = 0
                    if bundle.preserve_mask is not None:
                        lo_u8[bundle.preserve_mask >= 128] = 0
                    lo_u8[eff_alpha >= 0.45] = 0
                    if np.any(lo_u8):
                        ys_l, xs_l = np.where(lo_u8 > 0)
                        py0, py1 = max(0, int(ys_l.min()) - 14), min(h, int(ys_l.max()) + 15)
                        px0, px1 = max(0, int(xs_l.min()) - 14), min(w, int(xs_l.max()) + 15)
                        base_person = person_rgb.copy()
                        base_person[py0:py1, px0:px1] = cv2.inpaint(
                            person_rgb[py0:py1, px0:px1],
                            lo_u8[py0:py1, px0:px1],
                            inpaintRadius=5,
                            flags=cv2.INPAINT_TELEA,
                        )
                        lo_soft = np.clip(cv2.GaussianBlur(lo_u8.astype(np.float32) / 255.0, (5, 5), 0.9) * 1.15, 0.0, 1.0)
                        eff_alpha = np.maximum(eff_alpha, lo_soft).astype(np.float32)

        a3 = np.minimum(eff_alpha, wa_full)[:, :, None]
        blended = np.clip(
            base_person.astype(np.float32) * (1.0 - a3) + wp_lit.astype(np.float32) * a3,
            0.0,
            255.0,
        ).astype(np.uint8)
        rendered_rgb, eff_alpha = _apply_depth_and_neckline(
            rendered_rgb=blended,
            person_rgb=person_rgb,
            alpha=eff_alpha,
            torso_anchors=bundle.torso_anchors,
            keypoints_resized=bundle.keypoints_resized,
            preserve_mask=bundle.preserve_mask,
            clothing_type=clothing_type,
        )
        rendered_rgb = _apply_fabric_crispness(
            rendered_rgb, eff_alpha, amount=self.config.render_unsharp_amount * 0.8
        )
        return RenderedTryOnLayer(
            rendered_rgb=rendered_rgb,
            effective_alpha=eff_alpha,
            mode_used="geometric_fast",
            clothing_type=clothing_type,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata={"device_used": "cpu", "precision_used": "fp32", "peak_vram_mb": 0.0},
        )

    def combine_outfit_layers(
        self,
        bottom_layer: RenderedTryOnLayer,
        top_layer: RenderedTryOnLayer,
    ) -> RenderedTryOnLayer:
        """Layer a rendered Top cleanly OVER a rendered Bottom (with natural hem overlap)."""
        t0 = time.perf_counter()
        a_top = top_layer.effective_alpha.astype(np.float32)
        a3 = a_top[:, :, None]
        combined_rgb = np.clip(
            bottom_layer.rendered_rgb.astype(np.float32) * (1.0 - a3)
            + top_layer.rendered_rgb.astype(np.float32) * a3,
            0.0,
            255.0,
        ).astype(np.uint8)
        combined_alpha = np.clip(
            np.maximum(bottom_layer.effective_alpha, a_top),
            0.0,
            1.0,
        ).astype(np.float32)
        return RenderedTryOnLayer(
            rendered_rgb=combined_rgb,
            effective_alpha=combined_alpha,
            mode_used="outfit_layered",
            clothing_type="Outfit",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata={
                "bottom_mode": bottom_layer.mode_used,
                "top_mode": top_layer.mode_used,
                "device_used": top_layer.metadata.get("device_used", bottom_layer.metadata.get("device_used", "cpu")),
                "precision_used": top_layer.metadata.get("precision_used", "fp32"),
                "peak_vram_mb": max(
                    float(bottom_layer.metadata.get("peak_vram_mb", 0.0)),
                    float(top_layer.metadata.get("peak_vram_mb", 0.0)),
                ),
            },
        )
