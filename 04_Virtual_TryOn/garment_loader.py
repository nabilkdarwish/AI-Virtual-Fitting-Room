"""Garment loading, background removal (RGBA cutout), anchor detection, and caching."""

from __future__ import annotations

import atexit
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from .tryon_config import (
        DEFAULT_MULTICLASS_SEG_MODEL,
        DEFAULT_TRYON_CONFIG,
        TryOnConfig,
    )
except ImportError:
    from tryon_config import (
        DEFAULT_MULTICLASS_SEG_MODEL,
        DEFAULT_TRYON_CONFIG,
        TryOnConfig,
    )


_GARMENT_MODEL_SEGMENTER: Any | None = None
_GARMENT_MODEL_SEGMENTER_FAILED: bool = False
_GARMENT_SEG_LOCK = threading.Lock()


def _close_garment_segmenter() -> None:
    global _GARMENT_MODEL_SEGMENTER
    with _GARMENT_SEG_LOCK:
        if _GARMENT_MODEL_SEGMENTER is not None:
            try:
                _GARMENT_MODEL_SEGMENTER.close()
            except Exception:
                pass
            _GARMENT_MODEL_SEGMENTER = None


atexit.register(_close_garment_segmenter)


def _get_garment_multiclass_segmenter() -> Any | None:
    """Thread-safe lazy initializer for MediaPipe multiclass segmenter (catalog model stripping)."""
    global _GARMENT_MODEL_SEGMENTER, _GARMENT_MODEL_SEGMENTER_FAILED
    if _GARMENT_MODEL_SEGMENTER_FAILED:
        return None
    if _GARMENT_MODEL_SEGMENTER is not None:
        return _GARMENT_MODEL_SEGMENTER
    with _GARMENT_SEG_LOCK:
        if _GARMENT_MODEL_SEGMENTER_FAILED:
            return None
        if _GARMENT_MODEL_SEGMENTER is not None:
            return _GARMENT_MODEL_SEGMENTER
        model_path = Path(DEFAULT_MULTICLASS_SEG_MODEL)
        if not model_path.is_file():
            return None
        try:
            from mediapipe.tasks.python import BaseOptions, vision

            options = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(model_path.resolve())),
                running_mode=vision.RunningMode.IMAGE,
                output_confidence_masks=False,
                output_category_mask=True,
            )
            _GARMENT_MODEL_SEGMENTER = vision.ImageSegmenter.create_from_options(options)
            return _GARMENT_MODEL_SEGMENTER
        except Exception:
            _GARMENT_MODEL_SEGMENTER_FAILED = True
            return None


def _strip_human_model_if_present(
    rgb: np.ndarray,
    fg_mask: np.ndarray,
    clothing_type: str = "Tops",
) -> tuple[np.ndarray, bool]:
    """
    Detect if a catalog product image shows a human model wearing the garment
    (common in Fashion Product Images) and isolate ONLY the target garment pixels,
    removing the model's head, hair, arms, hands, and contrasting trousers.
    """
    segmenter = _get_garment_multiclass_segmenter()
    if segmenter is None:
        return fg_mask, False

    try:
        import mediapipe as mp

        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = segmenter.segment(mp_img)
        if result is None or result.category_mask is None:
            return fg_mask, False

        cat = np.squeeze(result.category_mask.numpy_view()).astype(np.uint8)
        if cat.shape != (h, w):
            cat = cv2.resize(cat, (w, h), interpolation=cv2.INTER_NEAREST)
    except Exception:
        return fg_mask, False

    # MediaPipe multiclass IDs: 1=hair, 2=body_skin, 3=face_skin, 4=clothes, 5=others
    fg_pixels = max(1, int(np.count_nonzero(fg_mask > 0)))
    face_hair_mask = ((cat == 1) | (cat == 3)) & (fg_mask > 0)
    skin_mask = (cat == 2) & (fg_mask > 0)
    non_cloth_person = ((cat == 1) | (cat == 2) | (cat == 3)) & (fg_mask > 0)

    face_hair_ratio = float(np.count_nonzero(face_hair_mask)) / float(fg_pixels)
    skin_ratio = float(np.count_nonzero(skin_mask)) / float(fg_pixels)

    # Trigger only when a human model is genuinely present in the product photo
    has_model = (face_hair_ratio >= 0.025) or (skin_ratio >= 0.08 and face_hair_ratio >= 0.01)
    if not has_model:
        return fg_mask, False

    # Subtract ONLY hair/face/skin from the solid foreground mask so graphic logos
    # and printed textures on shirts are NEVER punched out by multiclass uncertainty.
    clothes_mask = np.where((fg_mask > 0) & (~non_cloth_person), 255, 0).astype(np.uint8)
    # Also remove any stray pixels above the chin/neck line (top of face/hair)
    fh_ys = np.where(face_hair_mask)[0]
    if len(fh_ys) > 10:
        chin_y = int(np.percentile(fh_ys, 90))
        clothes_mask[:chin_y, :] = 0

    ctype = (clothing_type or "Tops").strip().lower()
    is_upper = any(k in ctype for k in ("top", "outer", "shirt", "jacket", "coat", "other"))
    if is_upper and "dress" not in ctype and "bottom" not in ctype:
        # Remove trousers/jeans at the bottom of upper-body model shots by detecting
        # where row-wise chromaticity shifts away from the shirt torso.
        ys, xs = np.where(clothes_mask > 0)
        if len(ys) >= 64:
            y_min, y_max = int(ys.min()), int(ys.max())
            span_h = max(1, y_max - y_min)
            # Reference torso color from upper-middle shirt (15%..55% of remaining clothes)
            ref_y1 = y_min + int(0.15 * span_h)
            ref_y2 = y_min + int(0.55 * span_h)
            ref_mask = np.zeros_like(clothes_mask)
            ref_mask[ref_y1 : max(ref_y1 + 1, ref_y2), :] = 255
            ref_pixels = (clothes_mask > 0) & (ref_mask > 0)
            if int(np.count_nonzero(ref_pixels)) >= 32:
                lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
                ref_median = np.median(lab[ref_pixels], axis=0)
                # Scan rows below 58% of height to find the shirt-hem -> jeans transition
                scan_start = y_min + int(0.58 * span_h)
                cut_y = y_max + 1
                for row_y in range(scan_start, y_max + 1):
                    row_xs = np.where(clothes_mask[row_y] > 0)[0]
                    if len(row_xs) < 6:
                        continue
                    row_med = np.median(lab[row_y, row_xs], axis=0)
                    row_dist = float(np.linalg.norm(row_med - ref_median))
                    if row_dist > 42.0:
                        cut_y = row_y
                        break
                if cut_y <= y_max:
                    clothes_mask[cut_y:, :] = 0

    clothes_mask = _keep_largest_component(clothes_mask)
    # Require a substantial shirt silhouette (at least 20% of original foreground)
    if int(np.count_nonzero(clothes_mask)) < int(0.20 * fg_pixels):
        return fg_mask, False
    return clothes_mask, True


@dataclass
class LoadedGarment:
    """Normalized garment asset with clean RGBA cutout, binary mask, and structural anchors."""

    rgb: np.ndarray  # (H, W, 3) uint8 RGB
    alpha: np.ndarray  # (H, W) float32 in [0.0, 1.0]
    rgba: np.ndarray  # (H, W, 4) uint8 RGBA
    mask: np.ndarray  # (H, W) uint8 binary (0 or 255)
    anchors: dict[str, tuple[float, float]] = field(default_factory=dict)
    clothing_type: str = "Tops"
    source_path: str | None = None
    bg_method_used: str = "alpha_only"

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


def _keep_largest_component(binary_mask: np.ndarray, min_area: int = 64) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if num_labels <= 1:
        return binary_mask.copy()
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    if int(areas[largest_idx - 1]) < min_area:
        return binary_mask.copy()
    return np.where(labels == largest_idx, 255, 0).astype(np.uint8)


def _fill_internal_holes(binary_mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes inside the garment mask without touching border background."""
    h, w = binary_mask.shape[:2]
    padded = cv2.copyMakeBorder(binary_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    outside_bg = flood[1:-1, 1:-1]
    holes = cv2.bitwise_not(outside_bg)
    return cv2.bitwise_or(binary_mask, holes)


def _estimate_border_background_mask(
    rgb: np.ndarray,
    lab_threshold: float,
) -> tuple[np.ndarray, float]:
    """
    Identify background pixels connected to the image border using CIE LAB distance.

    Border-seeded connectivity prevents interior white/light shirt regions from being erased.
    Returns `(foreground_mask_u8, border_color_std)`.
    """
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    border_px = max(2, min(h, w) // 25)
    border_samples = np.concatenate(
        [
            lab[:border_px, :, :].reshape(-1, 3),
            lab[-border_px:, :, :].reshape(-1, 3),
            lab[:, :border_px, :].reshape(-1, 3),
            lab[:, -border_px:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_samples, axis=0)
    border_std = float(np.mean(np.std(border_samples, axis=0)))

    dist = np.linalg.norm(lab - bg_median, axis=2)
    adaptive_thresh = max(lab_threshold, min(42.0, lab_threshold + 0.9 * border_std))
    bg_candidate = (dist <= adaptive_thresh).astype(np.uint8) * 255

    # Only keep background pixels that are 8-connected to at least one image border pixel
    num_labels, labels = cv2.connectedComponents(bg_candidate, connectivity=8)
    if num_labels <= 1:
        return np.full((h, w), 255, dtype=np.uint8), border_std

    border_label_ids = set(np.unique(labels[0, :]).tolist())
    border_label_ids.update(np.unique(labels[-1, :]).tolist())
    border_label_ids.update(np.unique(labels[:, 0]).tolist())
    border_label_ids.update(np.unique(labels[:, -1]).tolist())
    border_label_ids.discard(0)

    if not border_label_ids:
        return np.full((h, w), 255, dtype=np.uint8), border_std

    bg_connected = np.isin(labels, list(border_label_ids))
    fg_mask = np.where(bg_connected, 0, 255).astype(np.uint8)
    return fg_mask, border_std


def _refine_with_grabcut(
    rgb: np.ndarray,
    initial_fg_mask: np.ndarray,
    iterations: int = 3,
) -> np.ndarray:
    """Refine foreground garment mask with GrabCut initialized from the border mask."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return initial_fg_mask

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    fg_ratio = float(np.count_nonzero(initial_fg_mask)) / float(h * w)
    if 0.08 <= fg_ratio <= 0.92:
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        sure_fg = cv2.erode(initial_fg_mask, erode_k, iterations=1)
        probable_fg = cv2.dilate(initial_fg_mask, dilate_k, iterations=1)

        gc_mask[probable_fg > 0] = cv2.GC_PR_FGD
        gc_mask[sure_fg > 0] = cv2.GC_FGD
        gc_mask[0, :] = cv2.GC_BGD
        gc_mask[-1, :] = cv2.GC_BGD
        gc_mask[:, 0] = cv2.GC_BGD
        gc_mask[:, -1] = cv2.GC_BGD
        init_mode = cv2.GC_INIT_WITH_MASK
        rect = (1, 1, w - 2, h - 2)
    else:
        rect = (
            max(1, int(w * 0.08)),
            max(1, int(h * 0.06)),
            max(2, int(w * 0.84)),
            max(2, int(h * 0.88)),
        )
        init_mode = cv2.GC_INIT_WITH_RECT

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, rect, bgd_model, fgd_model, iterations, init_mode)
    except cv2.error:
        return initial_fg_mask

    fg = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    if np.count_nonzero(fg) < int(0.03 * h * w):
        return initial_fg_mask
    return fg


def _decontaminate_border_colors(rgb: np.ndarray, core_mask: np.ndarray) -> np.ndarray:
    """
    Extend interior garment colors into transparent/background border pixels via nearest-neighbor
    distance transform so bilinear warping never blends studio white or black RGB into edges.
    """
    rgb_clean = rgb.copy()
    bg_region = (core_mask == 0).astype(np.uint8)
    if np.any(bg_region) and np.any(core_mask > 0):
        _, labels = cv2.distanceTransformWithLabels(
            bg_region, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        fg_ys, fg_xs = np.where(core_mask > 0)
        idx = np.clip(labels - 1, 0, len(fg_ys) - 1)
        rgb_clean[bg_region > 0] = rgb[
            fg_ys[idx[bg_region > 0]], fg_xs[idx[bg_region > 0]]
        ]
    return rgb_clean


def remove_garment_background(
    image: np.ndarray,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
    clothing_type: str = "Tops",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Remove studio/product background and return `(rgb, alpha_f32, binary_mask_u8, method_used)`.

    Preserves existing alpha channels whenever a transparent PNG garment is provided,
    upscales low-res catalog thumbnails cleanly, and strips human models from on-model photos.
    """
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(
            f"Garment image must have shape (H, W, 3) or (H, W, 4), got {image.shape}."
        )

    img_u8 = (
        np.clip(image, 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
    )
    # Upscale tiny low-res catalog thumbnails (e.g. 60x80 Fashion Product Images) for clean segmentation & warping
    if img_u8.shape[2] == 3 and max(img_u8.shape[0], img_u8.shape[1]) < 240:
        scale = 256.0 / float(max(img_u8.shape[0], img_u8.shape[1]))
        img_u8 = cv2.resize(
            img_u8,
            (
                max(1, int(round(img_u8.shape[1] * scale))),
                max(1, int(round(img_u8.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
    method = config.bg_removal_method.lower()

    # 1. If RGBA already has meaningful transparency, trust it and decontaminate transparent RGB
    if img_u8.shape[2] == 4:
        rgb = img_u8[:, :, :3].copy()
        raw_alpha = img_u8[:, :, 3]
        transparent_ratio = float(np.mean(raw_alpha < 245))
        if method == "alpha_only" or transparent_ratio >= 0.02:
            alpha = (raw_alpha.astype(np.float32) / 255.0).clip(0.0, 1.0)
            mask = (raw_alpha >= 128).astype(np.uint8) * 255
            rgb_clean = (
                _decontaminate_border_colors(rgb, mask) if np.any(mask > 0) else rgb
            )
            return rgb_clean, alpha, mask, "alpha_channel"
    else:
        rgb = img_u8.copy()

    if method == "alpha_only":
        h, w = rgb.shape[:2]
        return (
            rgb,
            np.ones((h, w), dtype=np.float32),
            np.full((h, w), 255, dtype=np.uint8),
            "opaque_rgb",
        )

    fg_mask, border_std = _estimate_border_background_mask(
        rgb, lab_threshold=config.bg_lab_distance_threshold
    )
    fg_ratio = float(np.count_nonzero(fg_mask)) / float(
        max(1, rgb.shape[0] * rgb.shape[1])
    )

    used_method = "border_flood"
    if method == "grabcut" or (
        method == "auto" and (border_std > 12.0 or fg_ratio < 0.08 or fg_ratio > 0.94)
    ):
        fg_mask = _refine_with_grabcut(
            rgb, fg_mask, iterations=config.bg_grabcut_iterations
        )
        used_method = "grabcut"

    # Morphological cleanup + hole fill + largest connected component
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_k)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_k)
    fg_mask = _keep_largest_component(fg_mask)
    fg_mask = _fill_internal_holes(fg_mask)

    # Strip human model (head, hair, arms, trousers) if this is an on-model catalog photo
    if method != "alpha_only":
        stripped_mask, did_strip = _strip_human_model_if_present(
            rgb, fg_mask, clothing_type=clothing_type
        )
        if did_strip:
            fg_mask = cv2.morphologyEx(stripped_mask, cv2.MORPH_CLOSE, close_k)
            fg_mask = _keep_largest_component(fg_mask)
            fg_mask = _fill_internal_holes(fg_mask)
            used_method = "model_stripped_clothes"

    if np.count_nonzero(fg_mask) < 32:
        fg_mask = np.full(rgb.shape[:2], 255, dtype=np.uint8)
        used_method = "fallback_full"

    # Soft feathered alpha boundary to eliminate jagged stair-stepping
    # Erode slightly before feathering to trim studio white-edge bleed on low-res catalog JPEGs
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core_mask = cv2.erode(fg_mask, erode_k, iterations=1)
    if np.count_nonzero(core_mask) < 32:
        core_mask = fg_mask

    alpha = core_mask.astype(np.float32) / 255.0
    fk = max(1, int(config.garment_alpha_feather_kernel) | 1)
    if fk > 1:
        alpha = cv2.GaussianBlur(alpha, (fk, fk), sigmaX=0.0)
        alpha = np.clip(alpha, 0.0, 1.0)
        if float(alpha.max()) < 0.1:
            alpha = fg_mask.astype(np.float32) / 255.0

    rgb_clean = _decontaminate_border_colors(rgb, core_mask)
    return rgb_clean, alpha, fg_mask, used_method


def _crop_to_mask(
    rgb: np.ndarray,
    alpha: np.ndarray,
    mask: np.ndarray,
    padding_px: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tightly crop garment image and masks to the active foreground bounding box."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return rgb, alpha, mask

    h, w = mask.shape[:2]
    y1 = max(0, int(ys.min()) - padding_px)
    y2 = min(h, int(ys.max()) + 1 + padding_px)
    x1 = max(0, int(xs.min()) - padding_px)
    x2 = min(w, int(xs.max()) + 1 + padding_px)
    return (
        rgb[y1:y2, x1:x2].copy(),
        alpha[y1:y2, x1:x2].copy(),
        mask[y1:y2, x1:x2].copy(),
    )


def _row_span(
    mask: np.ndarray, y_ratio: float, fallback_x: tuple[float, float]
) -> tuple[float, float, float]:
    """Return `(x_left, x_right, y)` of active foreground pixels near `y_ratio` of garment height."""
    h, w = mask.shape[:2]
    y = int(np.clip(round(y_ratio * (h - 1)), 0, h - 1))
    band_top = max(0, y - max(1, h // 40))
    band_bot = min(h, y + max(2, h // 40) + 1)
    band = mask[band_top:band_bot, :]
    xs = np.where(np.any(band > 0, axis=0))[0]
    if len(xs) < 4:
        return fallback_x[0], fallback_x[1], float(y)
    return float(xs.min()), float(xs.max()), float(y)


def _central_torso_span(
    mask: np.ndarray,
    y_ratio: float,
    center_x: float,
    fallback_x: tuple[float, float],
) -> tuple[float, float, float]:
    """
    Return `(x_left, x_right, y)` of the contiguous central torso foreground run near `y_ratio`.

    Ignoring disconnected side sleeve islands prevents long-sleeve shirts, sweaters, and jackets
    from pulling waist/hem control points out to the sleeve cuffs during TPS warping.
    """
    h, w = mask.shape[:2]
    y = int(np.clip(round(y_ratio * (h - 1)), 0, h - 1))
    band_top = max(0, y - max(1, h // 40))
    band_bot = min(h, y + max(2, h // 40) + 1)
    band = mask[band_top:band_bot, :]
    occ = np.any(band > 0, axis=0)
    xs = np.where(occ)[0]
    if len(xs) < 4:
        return fallback_x[0], fallback_x[1], float(y)

    # Split occupied columns into contiguous runs
    splits = np.where(np.diff(xs) > 2)[0] + 1
    runs = np.split(xs, splits)
    if len(runs) == 1:
        return float(runs[0][0]), float(runs[0][-1]), float(y)

    # Pick the contiguous run enclosing center_x (or the widest run closest to center_x)
    best_run = None
    best_score = float("inf")
    for run in runs:
        if len(run) < 4:
            continue
        r_min, r_max = float(run[0]), float(run[-1])
        if r_min <= center_x <= r_max:
            best_run = run
            break
        dist = min(abs(center_x - r_min), abs(center_x - r_max))
        if dist < best_score:
            best_score = dist
            best_run = run

    if best_run is None:
        return float(xs.min()), float(xs.max()), float(y)
    return float(best_run[0]), float(best_run[-1]), float(y)


def detect_garment_anchors(mask: np.ndarray) -> dict[str, tuple[float, float]]:
    """
    Detect structural anchor points on a cropped garment mask for accurate alignment & TPS warping.

    Keys returned:
    `collar_center`, `left_shoulder`, `right_shoulder`, `chest_center`,
    `left_waist`, `right_waist`, `waist_center`, `left_hem`, `right_hem`, `hem_center`.
    """
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        return {
            "collar_center": (cx, 0.08 * h),
            "left_shoulder": (0.20 * w, 0.14 * h),
            "right_shoulder": (0.80 * w, 0.14 * h),
            "chest_center": (cx, 0.36 * h),
            "left_waist": (0.24 * w, 0.62 * h),
            "right_waist": (0.76 * w, 0.62 * h),
            "waist_center": (cx, 0.62 * h),
            "left_hem": (0.22 * w, 0.94 * h),
            "right_hem": (0.78 * w, 0.94 * h),
            "hem_center": (cx, 0.94 * h),
        }

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    gw = max(1.0, x_max - x_min)
    gh = max(1.0, y_max - y_min)
    cx = 0.5 * (x_min + x_max)

    # Collar center: top-most foreground pixel along the garment center line, clamped cleanly
    mid_col_lo = max(0, int(round(cx - 0.04 * gw)))
    mid_col_hi = min(w, int(round(cx + 0.04 * gw)) + 1)
    center_strip_ys = np.where(mask[:, mid_col_lo:mid_col_hi] > 0)[0]
    collar_y = (
        float(center_strip_ys.min()) if len(center_strip_ys) > 0 else y_min + 0.06 * gh
    )
    collar_y = float(np.clip(collar_y, y_min + 0.02 * gh, y_min + 0.16 * gh))

    # Waist / mid-torso row (~62% down from garment top) using central contiguous run (sleeve-safe!)
    waist_y_ratio = (y_min + 0.62 * gh) / max(1.0, float(h - 1))
    w_l, w_r, w_y = _central_torso_span(
        mask, waist_y_ratio, cx, (x_min + 0.20 * gw, x_max - 0.20 * gw)
    )
    torso_core_w = max(12.0, w_r - w_l)
    torso_cx = 0.5 * (w_l + w_r)

    # Bottom hem row (~92% down from garment top) using central contiguous run
    hem_y_ratio = (y_min + 0.92 * gh) / max(1.0, float(h - 1))
    h_l, h_r, h_y = _central_torso_span(mask, hem_y_ratio, torso_cx, (w_l, w_r))

    # Shoulder row: strictly below collar_y so source & target Y-ordering are always monotonic
    sh_target_y = max(y_min + 0.16 * gh, collar_y + 0.05 * gh)
    sh_y_ratio = sh_target_y / max(1.0, float(h - 1))
    sh_l, sh_r, sh_y = _row_span(
        mask, sh_y_ratio, (x_min + 0.15 * gw, x_max - 0.15 * gw)
    )
    sh_y = max(sh_y, collar_y + max(2.0, 0.04 * gh))

    # Cap shoulder anchor span relative to central torso width so outstretched sleeves don't shrink torso
    sh_span = sh_r - sh_l
    max_sh_span = max(torso_core_w * 1.28, 0.55 * gw)
    if sh_span > max_sh_span:
        sh_mid = 0.5 * (sh_l + sh_r)
        sh_l = sh_mid - 0.5 * max_sh_span
        sh_r = sh_mid + 0.5 * max_sh_span
    elif sh_span > 0.85 * gw:
        inset = 0.12 * sh_span
        sh_l += inset
        sh_r -= inset

    chest_y = y_min + 0.36 * gh

    return {
        "collar_center": (torso_cx, collar_y),
        "left_shoulder": (sh_l, sh_y),
        "right_shoulder": (sh_r, sh_y),
        "chest_center": (torso_cx, chest_y),
        "left_waist": (w_l, w_y),
        "right_waist": (w_r, w_y),
        "waist_center": (torso_cx, w_y),
        "left_hem": (h_l, h_y),
        "right_hem": (h_r, h_y),
        "hem_center": (0.5 * (h_l + h_r), h_y),
    }


def load_garment_from_array(
    image: np.ndarray,
    clothing_type: str = "Tops",
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
    source_path: str | None = None,
) -> LoadedGarment:
    """Process an in-memory RGB/RGBA numpy garment image into a `LoadedGarment`."""
    rgb, alpha, mask, method_used = remove_garment_background(
        image, config=config, clothing_type=clothing_type
    )
    rgb, alpha, mask = _crop_to_mask(
        rgb, alpha, mask, padding_px=config.garment_crop_padding_px
    )
    rgba = np.dstack([rgb, np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    anchors = detect_garment_anchors(mask)
    return LoadedGarment(
        rgb=rgb,
        alpha=alpha,
        rgba=rgba,
        mask=mask,
        anchors=anchors,
        clothing_type=clothing_type,
        source_path=source_path,
        bg_method_used=method_used,
    )


class GarmentLoader:
    """Stateful garment loader with stat-aware LRU caching for real-time virtual mirror execution."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config.validate()
        self._cache: OrderedDict[tuple[Any, ...], LoadedGarment] = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def load(
        self,
        garment: str | Path | Image.Image | np.ndarray | LoadedGarment,
        clothing_type: str = "Tops",
        config: TryOnConfig | None = None,
    ) -> LoadedGarment:
        """Load a garment from file path, PIL Image, numpy array, or existing `LoadedGarment`."""
        active_cfg = config if config is not None else self.config
        if isinstance(garment, LoadedGarment):
            return garment

        if isinstance(garment, (str, Path)):
            path = Path(garment).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Garment image not found: {path}")

            st_info = path.stat()
            cache_key = (
                str(path),
                st_info.st_mtime_ns,
                st_info.st_size,
                clothing_type,
                active_cfg.bg_removal_method,
                active_cfg.bg_lab_distance_threshold,
            )
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

            with Image.open(path) as raw_pil:
                pil_img = ImageOps.exif_transpose(raw_pil)
                # Preserve alpha if present, otherwise load as RGB
                if pil_img.mode in ("RGBA", "LA") or (
                    pil_img.mode == "P" and "transparency" in pil_img.info
                ):
                    arr = np.array(pil_img.convert("RGBA"), dtype=np.uint8)
                else:
                    arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)

            loaded = load_garment_from_array(
                arr,
                clothing_type=clothing_type,
                config=active_cfg,
                source_path=str(path),
            )
            self._cache[cache_key] = loaded
            while len(self._cache) > active_cfg.garment_cache_size:
                self._cache.popitem(last=False)
            return loaded

        if isinstance(garment, Image.Image):
            pil_img = ImageOps.exif_transpose(garment)
            mode = "RGBA" if "A" in pil_img.getbands() else "RGB"
            arr = np.array(pil_img.convert(mode), dtype=np.uint8)
            return load_garment_from_array(
                arr, clothing_type=clothing_type, config=active_cfg
            )

        if isinstance(garment, np.ndarray):
            return load_garment_from_array(
                garment, clothing_type=clothing_type, config=active_cfg
            )

        raise TypeError(f"Unsupported garment input type: {type(garment).__name__}")


def load_garment(
    garment: str | Path | Image.Image | np.ndarray | LoadedGarment,
    clothing_type: str = "Tops",
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> LoadedGarment:
    """Functional helper to load and cut out a garment image."""
    return GarmentLoader(config=config).load(garment, clothing_type=clothing_type)
