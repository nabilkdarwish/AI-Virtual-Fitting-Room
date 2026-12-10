"""Occlusion-aware garment compositing and native-resolution frame restoration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

try:
    from .rendering import RenderedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from rendering import RenderedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


@dataclass
class CompositeResult:
    """Output of compositing a rendered garment onto a person frame."""

    image: np.ndarray  # (H, W, 3) uint8 RGB
    effective_alpha: np.ndarray  # (H, W) float32 in [0.0, 1.0]
    occluded_ratio: float
    blend_mode: str


def _to_float_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    m = mask[:, :, 0] if mask.ndim == 3 else mask
    if m.shape[:2] != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    if m.dtype == np.uint8:
        return (m.astype(np.float32) / 255.0).clip(0.0, 1.0)
    f = m.astype(np.float32)
    if float(f.max()) > 1.0:
        f = f / 255.0
    return np.clip(f, 0.0, 1.0)


def _feather(alpha: np.ndarray, kernel_size: int, sigma: float = 0.0) -> np.ndarray:
    k = max(1, int(kernel_size) | 1)
    if k <= 1:
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)
    return np.clip(cv2.GaussianBlur(alpha.astype(np.float32), (k, k), sigmaX=sigma), 0.0, 1.0)


def build_effective_alpha(
    garment_alpha: np.ndarray,
    person_mask: np.ndarray | None = None,
    preserve_mask: np.ndarray | None = None,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> tuple[np.ndarray, float]:
    """
    Combine garment alpha with body silhouette containment and head/hand occlusion protection.

    Returns `(effective_alpha_f32, occluded_ratio)`.
    """
    h, w = garment_alpha.shape[:2]
    alpha = np.clip(garment_alpha.astype(np.float32), 0.0, 1.0)
    raw_area = float(np.sum(alpha))
    if raw_area <= 1e-4:
        return np.zeros((h, w), dtype=np.float32), 0.0

    # 1. Gentle person silhouette containment so loose garment edges don't float far in background
    #    Only constrain when person_mask agrees with the pose-aligned garment (guards against
    #    inverted classical/Otsu fallback masks on letterboxed widescreen webcam frames).
    if config.constrain_to_person_silhouette and person_mask is not None:
        p_u8 = (
            (person_mask >= 128).astype(np.uint8) * 255
            if person_mask.dtype == np.uint8
            else (person_mask >= 0.5).astype(np.uint8) * 255
        )
        if p_u8.shape[:2] != (h, w):
            p_u8 = cv2.resize(p_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.where(p_u8 > 0)
        if len(xs) >= 64:
            raw_overlap = float(np.sum(alpha * (p_u8 > 0).astype(np.float32))) / max(raw_area, 1e-4)
            if raw_overlap >= 0.45:
                person_w = max(16, int(xs.max() - xs.min()))
                margin_px = max(5, int(round(person_w * config.person_silhouette_margin_ratio)))
                # Perform large elliptical dilation on a 4x downsampled mask (~10x faster on CPU)
                if margin_px >= 9 and min(h, w) >= 128:
                    small_w, small_h = max(32, w // 4), max(32, h // 4)
                    small_k = max(3, int(round(margin_px / 4.0))) | 1
                    small_mask = cv2.resize(p_u8, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (small_k, small_k))
                    small_exp = cv2.dilate(small_mask, kernel, iterations=1)
                    expanded = cv2.resize(small_exp, (w, h), interpolation=cv2.INTER_LINEAR)
                else:
                    k = margin_px | 1
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                    expanded = cv2.dilate(p_u8, kernel, iterations=1)
                expanded_alpha = _feather(expanded.astype(np.float32) / 255.0, kernel_size=9, sigma=2.5)
                alpha = alpha * expanded_alpha

    # 2. Protect head, hair, face, neck, and exposed hands/forearms (always IN FRONT of garment)
    occluded_ratio = 0.0
    if preserve_mask is not None:
        pres_u8 = (
            (preserve_mask >= 128).astype(np.uint8) * 255
            if preserve_mask.dtype == np.uint8
            else (preserve_mask >= 0.5).astype(np.uint8) * 255
        )
        if pres_u8.shape[:2] != (h, w):
            pres_u8 = cv2.resize(pres_u8, (w, h), interpolation=cv2.INTER_NEAREST)
        if config.preserve_mask_dilate_px > 0:
            dk = (2 * int(config.preserve_mask_dilate_px) + 1)
            pres_u8 = cv2.dilate(
                pres_u8,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk)),
                iterations=1,
            )
        pres_alpha = _feather(
            pres_u8.astype(np.float32) / 255.0,
            kernel_size=config.preserve_mask_feather_kernel,
            sigma=1.5,
        )
        before_occ = float(np.sum(alpha))
        alpha = alpha * (1.0 - pres_alpha)
        after_occ = float(np.sum(alpha))
        if before_occ > 1e-4:
            occluded_ratio = float(np.clip((before_occ - after_occ) / before_occ, 0.0, 1.0))

    # 3. Anti-alias final boundary
    if config.blend_mode == "feathered" and config.edge_feather_kernel > 1:
        feathered = _feather(alpha, config.edge_feather_kernel, sigma=config.edge_feather_sigma)
        # Preserve full opacity in garment interior while softening only outer perimeter
        alpha = np.minimum(alpha, feathered) if float(alpha.max()) > 0.5 else feathered

    return np.clip(alpha, 0.0, 1.0).astype(np.float32), round(occluded_ratio, 4)


def composite_garment(
    person_rgb: np.ndarray,
    rendered: RenderedGarment,
    person_mask: np.ndarray | None = None,
    preserve_mask: np.ndarray | None = None,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
    blend_mode: str | None = None,
) -> CompositeResult:
    """Composite a rendered garment over `person_rgb` with shadow and occlusion handling."""
    h, w = person_rgb.shape[:2]
    active_mode = (blend_mode or config.blend_mode).lower()

    garment_rgb = rendered.rgb
    garment_alpha = rendered.alpha
    if garment_rgb.shape[:2] != (h, w):
        garment_rgb = cv2.resize(garment_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        garment_alpha = cv2.resize(garment_alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    effective_alpha, occluded_ratio = build_effective_alpha(
        garment_alpha=garment_alpha,
        person_mask=person_mask,
        preserve_mask=preserve_mask,
        config=config,
    )

    if float(effective_alpha.max()) <= 1e-4:
        return CompositeResult(
            image=person_rgb.copy(),
            effective_alpha=effective_alpha,
            occluded_ratio=occluded_ratio,
            blend_mode=active_mode,
        )

    # Apply subtle ambient contact shadow underneath the garment onto the person
    base_f = person_rgb.astype(np.float32)
    shadow = rendered.contact_shadow
    if shadow is not None and shadow.shape[:2] == (h, w) and float(shadow.max()) > 1e-4:
        # Don't cast shadow over protected face/head pixels excessively
        if preserve_mask is not None:
            pres_f = _to_float_mask(preserve_mask, (h, w))
            if pres_f is not None:
                shadow = shadow * (1.0 - 0.65 * pres_f)
        base_f = base_f * (1.0 - shadow[:, :, None])

    alpha_3 = effective_alpha[:, :, None]
    garment_f = garment_rgb.astype(np.float32)
    alpha_blended = np.clip(base_f * (1.0 - alpha_3) + garment_f * alpha_3, 0.0, 255.0).astype(
        np.uint8
    )

    if active_mode == "seamless":
        mask_u8 = np.ascontiguousarray((effective_alpha >= 0.45).astype(np.uint8) * 255)
        ys, xs = np.where(mask_u8 > 0)
        if len(xs) >= 100:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            # OpenCV seamlessClone requires the mask bbox to stay strictly inside frame bounds
            if x1 >= 2 and y1 >= 2 and x2 < w - 2 and y2 < h - 2:
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
                try:
                    src_bgr = np.ascontiguousarray(cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2BGR))
                    dst_bgr = np.ascontiguousarray(
                        cv2.cvtColor(np.clip(base_f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    )
                    cloned_bgr = cv2.seamlessClone(
                        src_bgr, dst_bgr, mask_u8, center, cv2.NORMAL_CLONE
                    )
                    cloned_rgb = cv2.cvtColor(cloned_bgr, cv2.COLOR_BGR2RGB)
                    # Blend 50/50 with alpha_blended to keep true garment colors vivid without color washout
                    merged = np.clip(
                        0.55 * alpha_blended.astype(np.float32)
                        + 0.45 * cloned_rgb.astype(np.float32),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                    # Strictly restore preserved face/hands pixels
                    if preserve_mask is not None:
                        pres_f = _to_float_mask(preserve_mask, (h, w))
                        if pres_f is not None:
                            p3 = _feather(pres_f, 5)[:, :, None]
                            merged = np.clip(
                                merged.astype(np.float32) * (1.0 - p3)
                                + person_rgb.astype(np.float32) * p3,
                                0.0,
                                255.0,
                            ).astype(np.uint8)
                    return CompositeResult(
                        image=merged,
                        effective_alpha=effective_alpha,
                        occluded_ratio=occluded_ratio,
                        blend_mode="seamless",
                    )
                except cv2.error:
                    pass

    return CompositeResult(
        image=alpha_blended,
        effective_alpha=effective_alpha,
        occluded_ratio=occluded_ratio,
        blend_mode=active_mode,
    )


def restore_to_original_frame(
    original_rgb: np.ndarray,
    composited_processed_rgb: np.ndarray,
    effective_alpha_processed: np.ndarray,
    transform_info: dict[str, Any] | None,
    contact_shadow_processed: np.ndarray | None = None,
) -> np.ndarray:
    """
    Map the try-on result from letterboxed working space (e.g. 512x512 from 02_Image_Processing)
    back onto the native full-resolution camera/photo frame so face & background remain razor-sharp.
    """
    if not transform_info:
        if composited_processed_rgb.shape[:2] == original_rgb.shape[:2]:
            return composited_processed_rgb
        return cv2.resize(
            composited_processed_rgb,
            (original_rgb.shape[1], original_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    proc_h, proc_w = composited_processed_rgb.shape[:2]
    pad_left = max(0, min(proc_w - 1, int(transform_info.get("pad_left", 0))))
    pad_top = max(0, min(proc_h - 1, int(transform_info.get("pad_top", 0))))

    raw_new_w = transform_info.get("resized_width", transform_info.get("new_width"))
    raw_new_h = transform_info.get("resized_height", transform_info.get("new_height"))
    if raw_new_w is None and "pad_right" in transform_info:
        raw_new_w = proc_w - pad_left - int(transform_info["pad_right"])
    if raw_new_h is None and "pad_bottom" in transform_info:
        raw_new_h = proc_h - pad_top - int(transform_info["pad_bottom"])
    if raw_new_w is None and "scale" in transform_info and "src_width" in transform_info:
        raw_new_w = int(round(float(transform_info["src_width"]) * float(transform_info["scale"])))
    if raw_new_h is None and "scale" in transform_info and "src_height" in transform_info:
        raw_new_h = int(round(float(transform_info["src_height"]) * float(transform_info["scale"])))

    new_w = max(1, min(proc_w - pad_left, int(raw_new_w if raw_new_w is not None else proc_w)))
    new_h = max(1, min(proc_h - pad_top, int(raw_new_h if raw_new_h is not None else proc_h)))
    src_h, src_w = original_rgb.shape[:2]

    crop_rgb = composited_processed_rgb[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    crop_alpha = effective_alpha_processed[pad_top : pad_top + new_h, pad_left : pad_left + new_w]

    if crop_rgb.size == 0 or crop_alpha.size == 0:
        return original_rgb.copy()

    # Fast-path: blend only inside the active bounding box of garment/shadow (bit-exact, ~5x faster)
    active_mask = crop_alpha > 1e-4
    if contact_shadow_processed is not None:
        crop_shadow = contact_shadow_processed[
            pad_top : pad_top + new_h, pad_left : pad_left + new_w
        ]
        if crop_shadow.size > 0:
            active_mask = active_mask | (crop_shadow > 1e-4)
    else:
        crop_shadow = None

    ys, xs = np.where(active_mask)
    if len(xs) == 0 or len(ys) == 0:
        return original_rgb.copy()

    sx = float(src_w) / float(max(1, new_w))
    sy = float(src_h) / float(max(1, new_h))
    cy1, cy2 = max(0, int(ys.min()) - 1), min(new_h, int(ys.max()) + 2)
    cx1, cx2 = max(0, int(xs.min()) - 1), min(new_w, int(xs.max()) + 2)

    oy1 = max(0, int(np.floor(cy1 * sy)))
    oy2 = min(src_h, max(oy1 + 1, int(np.ceil(cy2 * sy))))
    ox1 = max(0, int(np.floor(cx1 * sx)))
    ox2 = min(src_w, max(ox1 + 1, int(np.ceil(cx2 * sx))))
    rw, rh = ox2 - ox1, oy2 - oy1

    up_rgb = cv2.resize(
        crop_rgb[cy1:cy2, cx1:cx2], (rw, rh), interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)
    up_alpha = np.clip(
        cv2.resize(crop_alpha[cy1:cy2, cx1:cx2], (rw, rh), interpolation=cv2.INTER_LINEAR),
        0.0,
        1.0,
    ).astype(np.float32)

    restored = original_rgb.copy()
    roi_base = restored[oy1:oy2, ox1:ox2].astype(np.float32)
    if crop_shadow is not None and crop_shadow.size > 0:
        up_shadow = np.clip(
            cv2.resize(crop_shadow[cy1:cy2, cx1:cx2], (rw, rh), interpolation=cv2.INTER_LINEAR),
            0.0,
            0.45,
        )
        roi_base = roi_base * (1.0 - up_shadow[:, :, None])

    a3 = up_alpha[:, :, None]
    roi_out = roi_base * (1.0 - a3) + up_rgb * a3
    restored[oy1:oy2, ox1:ox2] = np.clip(roi_out, 0.0, 255.0).astype(np.uint8)
    return restored


class GarmentCompositor:
    """High-level compositor coordinating occlusion masking, blending, and resolution restore."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config.validate()

    def compose(
        self,
        person_rgb: np.ndarray,
        rendered: RenderedGarment,
        person_mask: np.ndarray | None = None,
        preserve_mask: np.ndarray | None = None,
        original_rgb: np.ndarray | None = None,
        transform_info: dict[str, Any] | None = None,
        blend_mode: str | None = None,
        config: TryOnConfig | None = None,
    ) -> CompositeResult:
        active_cfg = config if config is not None else self.config
        res = composite_garment(
            person_rgb=person_rgb,
            rendered=rendered,
            person_mask=person_mask,
            preserve_mask=preserve_mask,
            config=active_cfg,
            blend_mode=blend_mode,
        )
        if (
            active_cfg.restore_original_resolution
            and original_rgb is not None
            and transform_info is not None
        ):
            res.image = restore_to_original_frame(
                original_rgb=original_rgb,
                composited_processed_rgb=res.image,
                effective_alpha_processed=res.effective_alpha,
                transform_info=transform_info,
                contact_shadow_processed=rendered.contact_shadow,
            )
        return res
