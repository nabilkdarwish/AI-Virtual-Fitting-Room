"""Garment catalog browser, modesty filter, RGBA isolation, and anatomical anchor extraction."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    from .tryon_config import (
        DEFAULT_TRYON_CONFIG,
        EXCLUDED_ARTICLE_TYPES,
        EXCLUDED_NAME_KEYWORDS,
        PROJECT_ROOT,
        TryOnConfig,
    )
except ImportError:
    from tryon_config import (
        DEFAULT_TRYON_CONFIG,
        EXCLUDED_ARTICLE_TYPES,
        EXCLUDED_NAME_KEYWORDS,
        PROJECT_ROOT,
        TryOnConfig,
    )


@dataclass(frozen=True)
class GarmentItem:
    """Single garment catalog record matching Dataset/Catalog metadata schema."""

    product_id: str
    product_name: str
    target_category: str  # Men | Women | Boys | Girls
    clothing_type: str  # Tops | Bottoms | Dresses | Other
    article_type: str
    color: str
    image_path: Path
    is_hd: bool = False
    dataset_source: str = ""
    sub_category: str = ""
    crop_bottom_ratio: float | None = None
    body_length_profile: str = ""
    hem_extension_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "product_id": self.product_id,
            "product_name": self.product_name,
            "target_category": self.target_category,
            "clothing_type": self.clothing_type,
            "article_type": self.article_type,
            "color": self.color,
            "image_path": str(self.image_path),
            "is_hd": self.is_hd,
            "dataset_source": self.dataset_source,
            "sub_category": self.sub_category,
            "crop_bottom_ratio": self.crop_bottom_ratio,
            "body_length_profile": self.body_length_profile,
            "hem_extension_ratio": self.hem_extension_ratio,
        }


@dataclass
class GarmentPart:
    """Single articulated sub-part of a garment (e.g. torso, left_sleeve, right_sleeve, pelvis, left_leg, right_leg)."""

    name: str
    rgba: np.ndarray  # uint8 (h, w, 4) soft-feathered sub-part in full garment canvas coords
    control_points: np.ndarray  # float32 (K, 2) ordered anchor points for TPS warping
    z_order: int = 0
    premul_rgba: np.ndarray | None = None  # Cached float32 premultiplied RGBA for fast live TPS remap


@dataclass
class LoadedGarment:
    """Isolated, tightly-cropped RGBA garment with extracted anatomical control points."""

    rgba: np.ndarray  # uint8 (h, w, 4) RGBA
    rgb: np.ndarray  # uint8 (h, w, 3) RGB on neutral background
    alpha_mask: np.ndarray  # uint8 (h, w) 0..255
    clothing_type: str  # Tops | Bottoms | Dresses | Other
    anchors: dict[str, tuple[float, float]]  # Canonical pixel (x, y) anchor points in rgba space
    control_points: np.ndarray  # float32 (N, 2) ordered mesh control points for warping
    control_labels: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    parts: dict[str, GarmentPart] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.rgba.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgba.shape[1])


def is_garment_modest(article_type: str, product_name: str = "") -> bool:
    """Return False for innerwear, swimwear, nightwear, or other excluded items."""
    art = article_type.strip().casefold()
    if art in EXCLUDED_ARTICLE_TYPES:
        return False
    name_cf = f" {product_name.strip().casefold()} "
    return not any(kw in name_cf for kw in EXCLUDED_NAME_KEYWORDS)


def normalize_clothing_type(clothing_type: str | None, article_type: str = "") -> str:
    """Normalize arbitrary catalog strings into canonical 'Tops', 'Bottoms', 'Dresses', or 'Other'."""
    raw = " ".join((clothing_type or "").strip().casefold().replace("_", " ").replace("-", " ").split())
    art = " ".join(article_type.strip().casefold().replace("_", " ").replace("-", " ").split())

    # Resolve specific article_type BEFORE broad label so mislabeled catalog rows never fit wrong slots.
    if art in {
        "jeans",
        "trousers",
        "pants",
        "lounge pants",
        "shorts",
        "skirts",
        "track pants",
        "leggings",
        "jeggings",
        "capris",
        "salwar",
        "patiala",
        "churidar",
        "tights",
    }:
        return "Bottoms"
    if art in {
        "dresses",
        "dress",
        "jumpsuit",
        "jumpsuits",
        "rompers",
        "romper",
        "thobe",
        "thobes",
        "galabeya",
        "galabeyas",
        "jalabiya",
        "jalabiyas",
        "abaya",
        "abayas",
        "kaftan",
        "kaftans",
        "gown",
        "gowns",
        "robe",
        "robes",
    }:
        return "Dresses"
    if art in {
        "clothing set",
        "clothing sets",
        "set",
        "sets",
        "two piece set",
        "two piece sets",
        "outfit set",
        "outfit sets",
        "co ord set",
        "co ord sets",
        "coord set",
        "coord sets",
        "kurta sets",
        "kurta set",
        "tracksuits",
        "tracksuit",
        "suit",
        "suits",
        "tuxedo",
        "tuxedos",
        "two piece suit",
        "three piece suit",
        "apparel set",
        "lehenga choli",
        "salwar and dupatta",
        "dupatta",
        "suspenders",
        "sarees",
        "saree",
        "ties",
        "caps",
        "scarves",
        "mufflers",
        "stoles",
        "stockings",
    }:
        return "Other"
    if art in {
        "shirts",
        "tshirts",
        "jackets",
        "blazers",
        "sweaters",
        "sweatshirts",
        "kurtas",
        "kurtis",
        "tunics",
        "waistcoat",
        "nehru jackets",
        "shrug",
        "tops",
    }:
        return "Tops"
    if raw in {"bottoms", "bottom", "lower", "bottomwear"}:
        return "Bottoms"
    if raw in {"dresses", "dress", "full", "one piece"}:
        return "Dresses"
    if raw in {"tops", "top", "upper", "outerwear", "topwear"}:
        return "Tops"
    return "Tops" if raw == "" else "Other"


def _defringe_rgba_edges(rgba: np.ndarray, alpha_hi: int = 230, radius: int = 2) -> np.ndarray:
    """Propagate solid interior garment RGB outward over translucent fringe pixels (zero white/beige halo)."""
    alpha = rgba[:, :, 3]
    valid = alpha >= alpha_hi
    if not np.any(valid) or np.all(valid):
        return rgba
    out = rgba.copy()
    mask_u8 = valid.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(max(1, radius)):
        dil = cv2.dilate(mask_u8, kernel, iterations=1)
        ring = (dil > 0) & (mask_u8 == 0)
        if not np.any(ring):
            break
        weighted = out[:, :, :3].astype(np.float32) * mask_u8[:, :, None]
        sum_rgb = cv2.boxFilter(weighted, ddepth=cv2.CV_32F, ksize=(3, 3), normalize=False)
        cnt = cv2.boxFilter(mask_u8.astype(np.float32), ddepth=cv2.CV_32F, ksize=(3, 3), normalize=False)
        filled = np.clip(sum_rgb / np.maximum(cnt, 1.0)[:, :, None], 0.0, 255.0).astype(np.uint8)
        out[:, :, :3][ring] = filled[ring]
        mask_u8 = dil
    return out


def _corner_bilinear_bg_lab(lab: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Build smooth 2D bilinear wall-gradient prediction from the 4 corner patches."""
    h, w = lab.shape[:2]
    ck = max(3, min(h, w) // 14)
    tl = np.median(lab[:ck, :ck].reshape(-1, 3), axis=0)
    tr = np.median(lab[:ck, -ck:].reshape(-1, 3), axis=0)
    bl = np.median(lab[-ck:, :ck].reshape(-1, 3), axis=0)
    br = np.median(lab[-ck:, -ck:].reshape(-1, 3), axis=0)

    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    top_edge = tl[None, None, :] * (1.0 - xs) + tr[None, None, :] * xs
    bot_edge = bl[None, None, :] * (1.0 - xs) + br[None, None, :] * xs
    bg_surf = top_edge * (1.0 - ys) + bot_edge * ys

    corners = np.stack([tl, tr, bl, br], axis=0)
    corner_l = float(np.median(corners[:, 0]))
    corner_chroma = float(np.median(np.hypot(corners[:, 1] - 128.0, corners[:, 2] - 128.0)))
    return bg_surf.astype(np.float32), corner_l, corner_chroma


def _isolate_rgb_background_to_rgba(rgb: np.ndarray, clothing_type: str = "Tops") -> np.ndarray:
    """Convert any RGB studio/flat-lay garment photo into clean halo-free RGBA using gradient wall + GrabCut."""
    h, w = rgb.shape[:2]
    max_side = max(h, w)
    if max_side > 280:
        s = 280.0 / float(max_side)
        sw, sh = max(24, int(round(w * s))), max(24, int(round(h * s)))
        rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        rgb_s = rgb.copy()

    lab_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2GRAY)
    blur_s = cv2.GaussianBlur(gray_s.astype(np.float32), (5, 5), 0.0)
    local_std = cv2.GaussianBlur(np.abs(gray_s.astype(np.float32) - blur_s), (5, 5), 0.0)

    gx = cv2.Sobel(lab_s[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab_s[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)

    bg_surf, corner_l, corner_chroma = _corner_bilinear_bg_lab(lab_s)
    surf_dist = np.linalg.norm(lab_s - bg_surf, axis=2)

    b = max(2, min(sh, sw) // 25)
    top_m = np.median(lab_s[:b, :, :].reshape(-1, 3), axis=0)
    bot_m = np.median(lab_s[-b:, :, :].reshape(-1, 3), axis=0)
    left_m = np.median(lab_s[:, :b, :].reshape(-1, 3), axis=0)
    right_m = np.median(lab_s[:, -b:, :].reshape(-1, 3), axis=0)
    edge_dist = np.minimum(
        np.minimum(np.linalg.norm(lab_s - top_m, axis=2), np.linalg.norm(lab_s - bot_m, axis=2)),
        np.minimum(np.linalg.norm(lab_s - left_m, axis=2), np.linalg.norm(lab_s - right_m, axis=2)),
    )
    dist_min = np.minimum(surf_dist, edge_dist)
    chroma = np.hypot(lab_s[:, :, 1] - 128.0, lab_s[:, :, 2] - 128.0)

    c_surf = surf_dist[sh // 4 : (3 * sh) // 4, sw // 4 : (3 * sw) // 4]
    c_chroma = chroma[sh // 4 : (3 * sh) // 4, sw // 4 : (3 * sw) // 4]
    center_chroma_p75 = float(np.percentile(c_chroma, 75))
    center_surf_p50 = float(np.percentile(c_surf, 50))
    is_white_bg = corner_l > 195.0 and corner_chroma < 12.0
    is_white_on_white = is_white_bg and float(np.percentile(c_surf, 70)) < 11.0 and center_chroma_p75 < 10.0

    edges = cv2.Canny(cv2.GaussianBlur(gray_s, (5, 5), 0), 7, 22)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    # Bridge small contour breaks on pale Tops, but NEVER close across the narrow gap between pant legs!
    barrier_raw = (edges > 0) | (grad_mag > (6.0 if is_white_on_white else 9.0))
    if clothing_type == "Bottoms":
        has_barrier = barrier_raw
    else:
        has_barrier = (
            cv2.morphologyEx(
                barrier_raw.astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            )
            > 0
        )

    if clothing_type != "Bottoms" and is_white_on_white:
        flat_wall = (dist_min < 2.5) & (local_std < 1.1) & (~has_barrier)
    elif clothing_type != "Bottoms" and (center_chroma_p75 < 14.0 or center_surf_p50 < 26.0):
        # Pale/white/ivory Tops on studio grey or beige walls: stay strictly inside wall band & respect edges!
        flat_wall = ((dist_min < 7.5) & (local_std < 2.0) & (~has_barrier)) | ((dist_min < 4.0) & (~has_barrier))
    else:
        flat_wall = (
            (dist_min < 14.0)
            | ((surf_dist < 24.0) & (chroma < 12.0) & (local_std < 3.2))
            | ((edge_dist < 20.0) & (chroma < 11.0) & (local_std < 2.8))
        )
        is_white_on_white = False  # use full GrabCut cleanly for colorful garments & Bottoms inner-leg gaps

    _, cc_labels = cv2.connectedComponents(flat_wall.astype(np.uint8), connectivity=4)
    border_lbls = (
        set(np.unique(cc_labels[0, :]))
        | set(np.unique(cc_labels[-1, :]))
        | set(np.unique(cc_labels[:, 0]))
        | set(np.unique(cc_labels[:, -1]))
    )
    border_lbls.discard(0)
    bg_flood = np.isin(cc_labels, list(border_lbls))

    gc_mask = np.full((sh, sw), cv2.GC_PR_FGD if is_white_on_white else cv2.GC_PR_BGD, dtype=np.uint8)
    rim = np.zeros((sh, sw), dtype=bool)
    rim[:2, :] = True
    rim[:, :2] = True
    rim[:, -2:] = True
    if clothing_type != "Bottoms":
        rim[-2:, :] = True
    gc_mask[rim & (dist_min < (3.5 if is_white_on_white else 11.0))] = cv2.GC_BGD
    gc_mask[bg_flood] = cv2.GC_BGD

    if is_white_on_white:
        gc_mask[(~bg_flood) & ((local_std > 1.8) | (dist_min > 4.5))] = cv2.GC_FGD
        fg_s = np.where(~bg_flood, 255, 0).astype(np.uint8)
    else:
        gc_mask[(~bg_flood) & ((surf_dist > 9.0) | (chroma > 10.0) | (local_std > 2.2))] = cv2.GC_PR_FGD
        gc_mask[(~bg_flood) & ((surf_dist > 18.0) | (chroma > 15.0))] = cv2.GC_FGD
        if np.any(gc_mask == cv2.GC_BGD) and np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)):
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            bgr_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
            try:
                cv2.grabCut(bgr_s, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
                fg_s = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            except cv2.error:
                fg_s = np.where(~bg_flood, 255, 0).astype(np.uint8)
        else:
            fg_s = np.where(~bg_flood, 255, 0).astype(np.uint8)

        # Guard: if GrabCut collapsed a pale garment below ~10%, trust the edge-bounded flood inverse
        if float(np.count_nonzero(fg_s)) / float(fg_s.size) < 0.10 and float(np.count_nonzero(~bg_flood)) / float(fg_s.size) >= 0.15:
            fg_s = np.where(~bg_flood, 255, 0).astype(np.uint8)

    # Smooth morphology + keep single largest garment component
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_s = cv2.morphologyEx(fg_s, cv2.MORPH_OPEN, k_small)
    fg_s = cv2.morphologyEx(fg_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # Strip any lingering neutral low-chroma border pixels connected outside the garment
    fg_s[bg_flood & (dist_min < 12.0)] = 0

    num_c, c_labels, stats, _ = cv2.connectedComponentsWithStats(fg_s, connectivity=8)
    if num_c > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_s = np.where(c_labels == largest, 255, 0).astype(np.uint8)

    # Fill ONLY tiny interior holes (buttons/prints/logos <= 1.2% area) — NEVER enclose trouser leg gaps!
    fg_area = max(1, int(np.count_nonzero(fg_s)))
    inv_fg = cv2.bitwise_not(fg_s)
    num_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(inv_fg, connectivity=8)
    for idx in range(1, num_h):
        hx, hy, hbw, hbh, h_area = h_stats[idx]
        touches_border = hx == 0 or hy == 0 or (hx + hbw) >= sw or (hy + hbh) >= sh
        if not touches_border and h_area <= max(16, int(0.012 * fg_area)):
            fg_s[h_labels == idx] = 255

    # Upscale clean binary mask back to original (h, w) resolution
    if (sh, sw) != (h, w):
        fg_mask = cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_LINEAR)
        fg_mask = (fg_mask >= 128).astype(np.uint8) * 255
    else:
        fg_mask = fg_s

    if float(np.count_nonzero(fg_mask)) / float(fg_mask.size) < 0.03:
        fg_mask = np.full((h, w), 255, dtype=np.uint8)

    alpha = cv2.GaussianBlur(fg_mask, (3, 3), 0.55)
    rgba = np.dstack([rgb, alpha]).astype(np.uint8)
    return _defringe_rgba_edges(rgba, alpha_hi=230, radius=2)


def _crop_to_foreground(
    rgba: np.ndarray,
    alpha_threshold: int = 20,
    pad_ratio: float = 0.04,
) -> np.ndarray:
    """Tightly crop an RGBA garment around its alpha silhouette with small uniform padding."""
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha >= alpha_threshold)
    if len(xs) == 0 or len(ys) == 0:
        return rgba.copy()

    h, w = alpha.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1

    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    pad_x = max(2, int(round(bw * pad_ratio)))
    pad_y = max(2, int(round(bh * pad_ratio)))

    cropped = rgba[y0:y1, x0:x1].copy()
    return cv2.copyMakeBorder(
        cropped,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0, 0),
    )


def _row_span(alpha_bin: np.ndarray, y_ratio: float, fallback_x0: float, fallback_x1: float) -> tuple[float, float, float]:
    """Measure horizontal (left_x, right_x, y) extent of garment silhouette at relative height y_ratio."""
    h, w = alpha_bin.shape
    ys_all, _ = np.where(alpha_bin > 0)
    if len(ys_all) == 0:
        y = float(np.clip(y_ratio * (h - 1), 0, h - 1))
        return fallback_x0, fallback_x1, y

    y_min, y_max = float(ys_all.min()), float(ys_all.max())
    y = y_min + y_ratio * max(1.0, y_max - y_min)
    yi = int(np.clip(round(y), 0, h - 1))
    band = alpha_bin[max(0, yi - 2) : min(h, yi + 3), :]
    xs = np.where(band > 0)[1]
    if len(xs) < 4:
        return fallback_x0, fallback_x1, y
    return float(xs.min()), float(xs.max()), y


def extract_garment_anchors(
    alpha_mask: np.ndarray,
    clothing_type: str = "Tops",
    alpha_threshold: int = 20,
) -> tuple[dict[str, tuple[float, float]], np.ndarray, list[str]]:
    """Extract anatomical control points from the garment silhouette for accurate TPS/Perspective warping.

    Produces a 12-point structured mesh (4 rows x 3 columns: left, center, right) aligned with
    garment contour widths so shoulders, chest/sleeves, waist, and hem deform naturally.
    """
    alpha_bin = (alpha_mask >= alpha_threshold).astype(np.uint8) * 255
    ys, xs = np.where(alpha_bin > 0)
    h, w = alpha_bin.shape
    if len(xs) == 0 or len(ys) == 0:
        x0, x1, y0, y1 = 0.0, float(w - 1), 0.0, float(h - 1)
    else:
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())

    if clothing_type == "Bottoms":
        row_specs = [
            ("waist", 0.06),
            ("hip", 0.30),
            ("knee", 0.65),
            ("hem", 0.96),
        ]
    elif clothing_type == "Dresses":
        row_specs = [
            ("shoulder", 0.10),
            ("chest", 0.28),
            ("waist", 0.52),
            ("hem", 0.95),
        ]
    else:
        # Tops / Outerwear / Other
        row_specs = [
            ("shoulder", 0.14),
            ("chest", 0.38),
            ("waist", 0.70),
            ("hem", 0.96),
        ]

    anchors: dict[str, tuple[float, float]] = {}
    pts: list[tuple[float, float]] = []
    labels: list[str] = []

    raw_rows: list[tuple[str, float, float, float]] = []
    for row_name, y_frac in row_specs:
        lx, rx, y = _row_span(alpha_bin, y_frac, x0, x1)
        raw_rows.append((row_name, lx, rx, y))

    # Keep the center backbone aligned cleanly if one sleeve protrudes more than the other
    all_cxs = [0.5 * (lx + rx) for _, lx, rx, _ in raw_rows]
    med_cx = float(np.median(all_cxs)) if all_cxs else 0.5 * (x0 + x1)

    for row_name, lx, rx, y in raw_rows:
        cx = 0.5 * (lx + rx)
        if clothing_type != "Bottoms" and abs(cx - med_cx) > 0.08 * max(1.0, x1 - x0):
            cx = float(np.clip(med_cx, lx + 0.15 * max(1.0, rx - lx), rx - 0.15 * max(1.0, rx - lx)))
        for col_name, x_val in (("left", lx), ("center", cx), ("right", rx)):
            lbl = f"{row_name}_{col_name}"
            anchors[lbl] = (x_val, y)
            pts.append((x_val, y))
            labels.append(lbl)

    # Extra metadata anchors (top collar center & tight bbox corners)
    top_lx, top_rx, top_y = _row_span(alpha_bin, 0.02, x0, x1)
    anchors["collar_center"] = (0.5 * (top_lx + top_rx), top_y)
    anchors["bbox_tl"] = (x0, y0)
    anchors["bbox_br"] = (x1, y1)

    return anchors, np.array(pts, dtype=np.float32), labels


def _find_horizontal_runs(row_bool: np.ndarray, min_len: int = 6) -> list[tuple[int, int]]:
    """Return list of contiguous (start_x, end_x) foreground runs along a 1D boolean row."""
    padded = np.concatenate([[False], row_bool, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s + 1) >= min_len]


def _make_part_rgba(rgba: np.ndarray, part_weight_01: np.ndarray) -> np.ndarray:
    """Multiply garment RGBA alpha by a smooth float32 [0..1] part mask without haloing RGB."""
    out = rgba.copy()
    new_alpha = np.clip(rgba[:, :, 3].astype(np.float32) * part_weight_01, 0.0, 255.0).astype(np.uint8)
    out[:, :, 3] = new_alpha
    return out


def extract_garment_parts(
    rgba: np.ndarray,
    clothing_type: str = "Tops",
    alpha_threshold: int = 20,
) -> dict[str, GarmentPart]:
    """Decompose long-sleeve Tops (torso + 2 sleeves) or Bottoms (pelvis + 2 legs) for pose-following warp."""
    h, w = rgba.shape[:2]
    alpha_bin = rgba[:, :, 3] >= alpha_threshold
    ys, xs = np.where(alpha_bin)
    if len(xs) < 200 or len(ys) < 200:
        return {}

    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    gw = max(1.0, x1 - x0)
    gh = max(1.0, y1 - y0)
    cx = 0.5 * (x0 + x1)
    min_run = max(5, int(0.04 * gw))

    # --- CASE A: Bottoms (Pants / Jeans / Trousers / Shorts) -> pelvis + left_leg + right_leg ---
    if clothing_type == "Bottoms":
        crotch_y_px: int | None = None
        leg_rows: list[tuple[int, tuple[int, int], tuple[int, int]]] = []

        y_scan_start = int(round(y0 + 0.20 * gh))
        y_scan_end = int(round(y0 + 0.96 * gh))
        for yi in range(y_scan_start, min(h, y_scan_end), 2):
            runs = _find_horizontal_runs(alpha_bin[yi], min_len=min_run)
            if len(runs) >= 2:
                l_run, r_run = runs[0], runs[-1]
                if l_run[1] < r_run[0]:
                    if crotch_y_px is None:
                        crotch_y_px = yi
                    leg_rows.append((yi, l_run, r_run))

        if crotch_y_px is not None and len(leg_rows) >= 6:
            upper_gaps = [0.5 * (lr[1] + rr[0]) for _, lr, rr in leg_rows[: min(8, len(leg_rows))]]
            crotch_x = float(np.median(upper_gaps))
            crotch_y = float(crotch_y_px)
        else:
            # Fallback for narrow-gap / touching-leg catalog pants: split cleanly along the midline seam!
            crotch_y = float(y0 + 0.34 * gh)
            y_lo = int(np.clip(round(crotch_y), 0, h - 1))
            y_hi = int(np.clip(round(y0 + 0.95 * gh), y_lo + 4, h))
            x_mid_lo = int(np.clip(round(cx - 0.10 * gw), 0, w - 1))
            x_mid_hi = int(np.clip(round(cx + 0.10 * gw), x_mid_lo + 1, w))
            gray_band = cv2.cvtColor(rgba[y_lo:y_hi, x_mid_lo:x_mid_hi, :3], cv2.COLOR_RGB2GRAY)
            col_scores = gray_band.mean(axis=0)
            split_xi = x_mid_lo + int(np.argmin(col_scores))
            crotch_x = float(split_xi)
            leg_rows = []
            for yi in range(y_lo, y_hi, 2):
                xs_row = np.where(alpha_bin[yi])[0]
                if len(xs_row) >= 6:
                    lx_r, rx_r = int(xs_row.min()), int(xs_row.max())
                    if lx_r + 3 < split_xi < rx_r - 3:
                        leg_rows.append((yi, (lx_r, split_xi - 1), (split_xi + 1, rx_r)))
            if len(leg_rows) < 6:
                return {}

        def _leg_span_at(frac: float, side: str) -> tuple[float, float, float]:
            target_y = y0 + frac * gh
            nearest = min(leg_rows, key=lambda r: abs(r[0] - target_y))
            yi, lr, rr = nearest
            if side == "left":
                return float(lr[0]), float(lr[1]), float(yi)  # outer, inner, y
            return float(rr[1]), float(rr[0]), float(yi)  # outer, inner, y

        # Pelvis mask (top down to crotch + 12% overlap) & Left/Right leg masks separated cleanly around crotch_x
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        overlap_y = max(10.0, 0.11 * gh)
        pelvis_w = np.clip((crotch_y + overlap_y - yy) / max(6.0, 0.06 * gh), 0.0, 1.0)

        leg_top_fade = np.clip((yy - (crotch_y - overlap_y)) / max(6.0, 0.07 * gh), 0.0, 1.0)
        left_side = np.clip((crotch_x + 4.0 - xx) / 4.0, 0.0, 1.0)
        right_side = np.clip((xx - (crotch_x - 4.0)) / 4.0, 0.0, 1.0)
        left_leg_w = leg_top_fade * left_side
        right_leg_w = leg_top_fade * right_side

        a_u8 = alpha_bin.astype(np.uint8) * 255
        w_lx, w_rx, w_y = _row_span(a_u8, 0.05, x0, x1)
        crotch_frac = float(np.clip((crotch_y - y0) / gh, 0.22, 0.55))
        h_lx, h_rx, _ = _row_span(a_u8, crotch_frac, x0, x1)
        pelvis_pts = np.array(
            [
                [w_lx, w_y],
                [0.5 * (w_lx + w_rx), w_y],
                [w_rx, w_y],
                [h_lx, crotch_y],
                [crotch_x, crotch_y],
                [h_rx, crotch_y],
            ],
            dtype=np.float32,
        )

        # Anchor leg top just below crotch split where outer/inner sit on SOLID leg fabric (zero white inner-thigh sliver!)
        thigh_frac = min(0.75, crotch_frac + 0.05)
        knee_frac = min(0.84, crotch_frac + 0.50 * (0.96 - crotch_frac))
        parts: dict[str, GarmentPart] = {
            "pelvis": GarmentPart(
                name="pelvis",
                rgba=_make_part_rgba(rgba, pelvis_w),
                control_points=pelvis_pts,
                z_order=1,
            )
        }
        for side, w_mask in (("left", left_leg_w), ("right", right_leg_w)):
            th_out, th_in, th_y = _leg_span_at(thigh_frac, side)
            kn_out, kn_in, kn_y = _leg_span_at(knee_frac, side)
            an_out, an_in, an_y = _leg_span_at(0.95, side)
            leg_pts = np.array(
                [
                    [th_out, th_y],
                    [th_in, th_y],
                    [kn_out, kn_y],
                    [kn_in, kn_y],
                    [an_out, an_y],
                    [an_in, an_y],
                ],
                dtype=np.float32,
            )
            parts[f"{side}_leg"] = GarmentPart(
                name=f"{side}_leg",
                rgba=_make_part_rgba(rgba, w_mask),
                control_points=leg_pts,
                z_order=0,
            )
        return parts

    # --- CASE B: Long-Sleeve Tops / Outerwear / Dresses -> torso + left_sleeve + right_sleeve ---
    if clothing_type in ("Tops", "Outerwear", "Dresses", "Other"):
        tri_rows: list[tuple[int, tuple[int, int], tuple[int, int], tuple[int, int]]] = []
        for frac in (0.50, 0.56, 0.62, 0.68, 0.74, 0.78, 0.82, 0.86, 0.89, 0.91, 0.93, 0.95):
            yi = int(np.clip(round(y0 + frac * gh), 0, h - 1))
            runs = _find_horizontal_runs(alpha_bin[yi], min_len=min_run)
            if len(runs) >= 3:
                # Pick left-most sleeve, center torso (containing cx), right-most sleeve
                mid_candidates = [r for r in runs if r[0] <= cx <= r[1]]
                if mid_candidates:
                    mid = mid_candidates[0]
                    left_r = runs[0]
                    right_r = runs[-1]
                    if left_r[1] < mid[0] and right_r[0] > mid[1]:
                        tri_rows.append((yi, left_r, mid, right_r))

        if len(tri_rows) < 2:
            return {}

        tx_l = float(np.median([m[0] for _, _, m, _ in tri_rows]))
        tx_r = float(np.median([m[1] for _, _, m, _ in tri_rows]))
        torso_w = max(16.0, tx_r - tx_l)
        torso_cx = 0.5 * (tx_l + tx_r)

        # Measure true central torso bottom edge (handles cropped sweatshirts where sleeves dangle lower!)
        core_l = max(0, int(round(tx_l + 0.16 * torso_w)))
        core_r = min(w, int(round(tx_r - 0.16 * torso_w)) + 1)
        core_ys = np.where(alpha_bin[:, core_l:core_r])[0] if core_r > core_l else np.array([], dtype=np.int64)
        torso_y_bot = float(core_ys.max()) if len(core_ys) else float(y1)
        torso_y_bot = float(np.clip(torso_y_bot, y0 + 0.42 * gh, y1))
        t_gh = max(16.0, torso_y_bot - y0)

        y_armpit = y0 + 0.36 * t_gh

        # Measure full outer garment edges at shoulder, bicep, elbow, wrist cuff.
        # For cropped tops where cuffs hang BELOW torso_y_bot (leaving 2 sleeve runs), track cuffs down to 0.95*gh!
        a_u8 = alpha_bin.astype(np.uint8) * 255
        sh_lx, sh_rx, y_sh = _row_span(a_u8, 0.14 * (t_gh / gh), x0, x1)
        bi_lx, bi_rx, y_bi = _row_span(a_u8, 0.24, x0, x1)
        wr_y_i, l_wr_run, _, r_wr_run = tri_rows[-1]
        for frac in (0.80, 0.84, 0.88, 0.92, 0.95):
            yi = int(np.clip(round(y0 + frac * gh), 0, h - 1))
            if yi <= wr_y_i:
                continue
            runs = _find_horizontal_runs(alpha_bin[yi], min_len=min_run)
            if len(runs) >= 2 and runs[0][1] < torso_cx and runs[-1][0] > torso_cx:
                wr_y_i = yi
                l_wr_run = runs[0]
                r_wr_run = runs[-1]
        y_wr = float(wr_y_i)
        if y_wr <= y_bi + max(12.0, 0.12 * gh):
            return {}
        el_row = min(tri_rows, key=lambda r: abs(r[0] - 0.5 * (y_bi + y_wr)))
        y_el = float(el_row[0])
        el_lx = float(el_row[1][0])
        el_rx = float(el_row[3][1])

        # Build clean anatomical seam:
        # - Torso keeps the ENTIRE full shoulder-to-shoulder top cap [sh_lx..sh_rx] above armpit
        #   so collar + BOTH shoulders render in one continuous gap-free piece, tapering into [tx_l..tx_r] at armpit,
        #   and stops cleanly at torso_y_bot so cropped bottoms never pull transparent/ghost pixels!
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        above_t = np.clip((y_armpit - yy) / max(10.0, y_armpit - y_sh), 0.0, 1.0)

        t_left_edge = tx_l + above_t * (sh_lx - tx_l)
        t_right_edge = tx_r + above_t * (sh_rx - tx_r)
        feather_px = max(5.0, 0.025 * torso_w)
        horiz_mask = np.clip((xx - (t_left_edge - feather_px)) / (2.0 * feather_px), 0.0, 1.0) * np.clip(
            ((t_right_edge + feather_px) - xx) / (2.0 * feather_px), 0.0, 1.0
        )
        bot_mask = np.clip((torso_y_bot + feather_px - yy) / (2.0 * feather_px), 0.0, 1.0)
        torso_w_mask = horiz_mask * bot_mask

        # Sleeves overlap slightly inside tx_l/tx_r below armpit and well behind shoulder cap above armpit
        ls_cut_x = tx_l + above_t * (0.24 * torso_w)
        ls_w_mask = np.clip((ls_cut_x + feather_px - xx) / (2.0 * feather_px), 0.0, 1.0)

        rs_cut_x = tx_r - above_t * (0.24 * torso_w)
        rs_w_mask = np.clip((xx - (rs_cut_x - feather_px)) / (2.0 * feather_px), 0.0, 1.0)

        # Torso 12-pt mesh: shoulder cap tapering into true torso walls down to torso_y_bot
        torso_pts: list[list[float]] = [
            [sh_lx, y_sh],
            [torso_cx, y_sh],
            [sh_rx, y_sh],
        ]
        for frac in (0.38, 0.70, 0.96):
            yi = y0 + frac * t_gh
            torso_pts.extend([[tx_l, yi], [torso_cx, yi], [tx_r, yi]])

        # Sleeves 6-pt bone meshes: level horizontal pairs (bicep -> elbow -> wrist)
        ls_pts = np.array(
            [
                [bi_lx, y_bi],
                [tx_l + 0.12 * torso_w, y_bi],
                [el_lx, y_el],
                [tx_l + 0.02 * torso_w, y_el],
                [float(l_wr_run[0]), y_wr],
                [float(l_wr_run[1]), y_wr],
            ],
            dtype=np.float32,
        )
        rs_pts = np.array(
            [
                [bi_rx, y_bi],
                [tx_r - 0.12 * torso_w, y_bi],
                [el_rx, y_el],
                [tx_r - 0.02 * torso_w, y_el],
                [float(r_wr_run[1]), y_wr],
                [float(r_wr_run[0]), y_wr],
            ],
            dtype=np.float32,
        )

        return {
            "torso": GarmentPart(
                name="torso",
                rgba=_make_part_rgba(rgba, torso_w_mask),
                control_points=np.array(torso_pts, dtype=np.float32),
                z_order=1,
            ),
            "left_sleeve": GarmentPart(
                name="left_sleeve",
                rgba=_make_part_rgba(rgba, ls_w_mask),
                control_points=ls_pts,
                z_order=0,
            ),
            "right_sleeve": GarmentPart(
                name="right_sleeve",
                rgba=_make_part_rgba(rgba, rs_w_mask),
                control_points=rs_pts,
                z_order=0,
            ),
        }

    return {}


class GarmentLoader:
    """Loads, filters, isolates, and caches garments from Dataset/Catalog or arbitrary image inputs."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config
        self._catalog: list[GarmentItem] | None = None
        self._by_id: dict[str, GarmentItem] = {}
        self._cache: dict[str, LoadedGarment] = {}

    def load_catalog(self, force_reload: bool = False) -> list[GarmentItem]:
        """Load HD Studio + Standard Fashion catalog records with modesty filtering."""
        if self._catalog is not None and not force_reload:
            return list(self._catalog)

        items: list[GarmentItem] = []
        seen_ids: set[str] = set()

        def _ingest(meta_path: Path, is_hd_default: bool) -> None:
            if not meta_path.is_file():
                return
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            records = raw if isinstance(raw, list) else raw.get("items", [])
            for rec in records:
                pid = str(rec.get("product_id", "")).strip()
                if not pid or pid in seen_ids:
                    continue
                art = str(rec.get("article_type", ""))
                pname = str(rec.get("product_name", pid))
                if self.config.enforce_modesty_filter and not is_garment_modest(art, pname):
                    continue
                rel_img = str(rec.get("image_path", "")).strip()
                if not rel_img:
                    continue
                img_path = Path(rel_img)
                if not img_path.is_absolute():
                    img_path = PROJECT_ROOT / img_path
                if not img_path.is_file():
                    continue
                seen_ids.add(pid)
                try:
                    hem_extension_ratio = (
                        float(rec["hem_extension_ratio"]) if rec.get("hem_extension_ratio") is not None else None
                    )
                except (TypeError, ValueError):
                    hem_extension_ratio = None
                norm_ctype = normalize_clothing_type(rec.get("clothing_type"), art)
                pname_cf = pname.casefold()
                if norm_ctype == "Tops" and any(
                    kw in pname_cf
                    for kw in ("galabeya", "galabiya", "jalabiya", "thobe", "abaya", "kaftan", "maxi dress", "evening gown")
                ):
                    norm_ctype = "Dresses"
                items.append(
                    GarmentItem(
                        product_id=pid,
                        product_name=pname,
                        target_category=str(rec.get("target_category", "Men")),
                        clothing_type=norm_ctype,
                        article_type=art or "Tops",
                        color=str(rec.get("color", "Unknown")),
                        image_path=img_path,
                        is_hd=bool(rec.get("is_hd", is_hd_default)),
                        dataset_source=str(rec.get("dataset_source", "")),
                        sub_category=str(rec.get("sub_category", "")),
                        crop_bottom_ratio=float(rec["crop_bottom_ratio"]) if rec.get("crop_bottom_ratio") else None,
                        body_length_profile=str(rec.get("body_length_profile", "")),
                        hem_extension_ratio=hem_extension_ratio,
                    )
                )

        # Load HD Studio first so high-resolution garments take priority
        _ingest(self.config.hd_catalog_metadata_path, is_hd_default=True)
        _ingest(self.config.catalog_metadata_path, is_hd_default=False)

        self._catalog = items
        self._by_id = {it.product_id: it for it in items}
        return list(items)

    def list_items(
        self,
        target_category: str | None = None,
        clothing_type: str | None = None,
        color: str | None = None,
        hd_only: bool = False,
        search: str | None = None,
        limit: int | None = None,
    ) -> list[GarmentItem]:
        """Filter catalog garments by gender/age category, clothing type, color, HD flag, or query."""
        items = self.load_catalog()
        out: list[GarmentItem] = []
        cat_cf = target_category.strip().casefold() if target_category else None
        type_norm = normalize_clothing_type(clothing_type) if clothing_type else None
        color_cf = color.strip().casefold() if color else None
        q_cf = search.strip().casefold() if search else None

        for it in items:
            if hd_only and not it.is_hd:
                continue
            if cat_cf and cat_cf != "all" and it.target_category.casefold() != cat_cf:
                continue
            if type_norm and it.clothing_type != type_norm:
                continue
            if color_cf and color_cf != "all" and color_cf not in it.color.casefold():
                continue
            if q_cf and q_cf not in it.product_name.casefold() and q_cf not in it.article_type.casefold():
                continue
            out.append(it)
            if limit is not None and len(out) >= limit:
                break
        return out

    def get_item(self, product_id: str) -> GarmentItem:
        """Retrieve a catalog item by product_id."""
        self.load_catalog()
        if product_id not in self._by_id:
            raise KeyError(f"Garment product_id not found in catalog: {product_id!r}")
        return self._by_id[product_id]

    def load_from_array(
        self,
        image: np.ndarray,
        clothing_type: str = "Tops",
        metadata: dict[str, Any] | None = None,
    ) -> LoadedGarment:
        """Prepare an RGB or RGBA numpy array as a tightly-cropped LoadedGarment with anchors."""
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(f"Expected (H, W, 3) RGB or (H, W, 4) RGBA array, got {getattr(image, 'shape', None)}.")

        meta = dict(metadata or {})
        declared_type = meta.get("clothing_type") if clothing_type is None else clothing_type
        norm_type = normalize_clothing_type(declared_type or "Tops", str(meta.get("article_type", "")))
        arr = np.clip(image, 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image

        # Crop attached studio shoes when annotated (e.g. HDM006 / HDM011 trousers)
        crop_r = metadata.get("crop_bottom_ratio") if metadata else None
        if crop_r is not None and 0.5 < float(crop_r) < 0.99:
            cut_h = max(16, int(round(arr.shape[0] * float(crop_r))))
            arr = arr[:cut_h, :]

        # Upscale small Fashion Product thumbnails cleanly BEFORE GrabCut so masks & seams stay sharp
        ah, aw = arr.shape[:2]
        if min(ah, aw) < 200:
            up_scale = 200.0 / float(max(1, min(ah, aw)))
            arr = cv2.resize(
                arr,
                (max(1, int(round(aw * up_scale))), max(1, int(round(ah * up_scale)))),
                interpolation=cv2.INTER_CUBIC,
            )

        if arr.shape[2] == 4:
            alpha_ch = arr[:, :, 3]
            if int(alpha_ch.min()) >= 250:
                rgba = _isolate_rgb_background_to_rgba(arr[:, :, :3], clothing_type=norm_type)
            else:
                rgba = _defringe_rgba_edges(arr.copy(), alpha_hi=230, radius=2)
        else:
            rgba = _isolate_rgb_background_to_rgba(arr, clothing_type=norm_type)

        cropped = _crop_to_foreground(
            rgba,
            alpha_threshold=self.config.alpha_threshold,
            pad_ratio=self.config.crop_padding_ratio,
        )
        ch, cw = cropped.shape[:2]
        if min(ch, cw) < self.config.min_garment_dim:
            scale = float(self.config.min_garment_dim) / float(max(1, min(ch, cw)))
            cropped = cv2.resize(
                cropped,
                (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
                interpolation=cv2.INTER_CUBIC,
            )

        alpha_mask = cropped[:, :, 3].copy()
        alpha_f = (alpha_mask.astype(np.float32) / 255.0)[:, :, None]
        bg = np.array(self.config.aligned_rgb_background, dtype=np.float32)
        rgb = np.clip(cropped[:, :, :3].astype(np.float32) * alpha_f + bg * (1.0 - alpha_f), 0, 255).astype(
            np.uint8
        )

        anchors, ctrl_pts, ctrl_labels = extract_garment_anchors(
            alpha_mask,
            clothing_type=norm_type,
            alpha_threshold=self.config.alpha_threshold,
        )
        parts = extract_garment_parts(
            cropped,
            clothing_type=norm_type,
            alpha_threshold=self.config.alpha_threshold,
        )
        out_meta = dict(metadata or {})
        if norm_type != "Bottoms":
            alpha_fg = alpha_mask >= self.config.alpha_threshold
            fg_ys, fg_xs = np.where(alpha_fg)
            if len(fg_ys) > 0 and len(fg_xs) > 0:
                fy0, fy1 = int(fg_ys.min()), int(fg_ys.max())
                fx0, fx1 = int(fg_xs.min()), int(fg_xs.max())
                fcx = 0.5 * (fx0 + fx1)
                c_half = max(3, int(round(0.08 * max(1, fx1 - fx0))))
                c_ys = np.where(alpha_fg[:, max(0, int(fcx) - c_half) : min(alpha_mask.shape[1], int(fcx) + c_half + 1)])[0]
                center_h = float(int(c_ys.max()) - int(c_ys.min())) if len(c_ys) else float(max(1, fy1 - fy0))
                if "torso" in parts:
                    tpts = parts["torso"].control_points
                    torso_core_w = max(8.0, float(tpts[5, 0] - tpts[3, 0]))
                    center_h = max(8.0, float(tpts[-1, 1] - float(fy0)))
                else:
                    # Estimate core waist/chest width ignoring flared sleeves where possible
                    waist_lx, waist_rx, _ = _row_span((alpha_fg.astype(np.uint8) * 255), 0.72, float(fx0), float(fx1))
                    torso_core_w = max(8.0, float(waist_rx - waist_lx))
                out_meta["torso_aspect_ratio"] = round(center_h / torso_core_w, 3)
        return LoadedGarment(
            rgba=cropped,
            rgb=rgb,
            alpha_mask=alpha_mask,
            clothing_type=norm_type,
            anchors=anchors,
            control_points=ctrl_pts,
            control_labels=ctrl_labels,
            metadata=out_meta,
            parts=parts,
        )

    def load_from_path(
        self,
        image_path: str | Path,
        clothing_type: str = "Tops",
        metadata: dict[str, Any] | None = None,
    ) -> LoadedGarment:
        """Load a garment image file from disk (handling EXIF orientation & alpha)."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Garment image not found: {path}")

        cache_key = f"{path.resolve()}::{clothing_type}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        with Image.open(path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode in ("RGBA", "LA") or "transparency" in pil_img.info:
                arr = np.asarray(pil_img.convert("RGBA"), dtype=np.uint8)
            else:
                arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

        meta = {"image_path": str(path), **(metadata or {})}
        loaded = self.load_from_array(arr, clothing_type=clothing_type, metadata=meta)
        self._cache[cache_key] = loaded
        return loaded

    def load(
        self,
        garment: str | Path | GarmentItem | LoadedGarment | np.ndarray,
        clothing_type: str | None = None,
    ) -> LoadedGarment:
        """Unified garment loader accepting product_id, file Path, GarmentItem, LoadedGarment, or ndarray."""
        if isinstance(garment, LoadedGarment):
            return garment
        if isinstance(garment, np.ndarray):
            return self.load_from_array(garment, clothing_type=clothing_type or "Tops")
        if isinstance(garment, GarmentItem):
            return self.load_from_path(
                garment.image_path,
                clothing_type=clothing_type or garment.clothing_type,
                metadata=garment.to_dict(),
            )
        if isinstance(garment, (str, Path)):
            p = Path(garment)
            if p.is_file():
                return self.load_from_path(p, clothing_type=clothing_type or "Tops")
            # Try catalog product_id lookup
            item = self.get_item(str(garment))
            return self.load_from_path(
                item.image_path,
                clothing_type=clothing_type or item.clothing_type,
                metadata=item.to_dict(),
            )
        raise TypeError(f"Unsupported garment source type: {type(garment).__name__}")
