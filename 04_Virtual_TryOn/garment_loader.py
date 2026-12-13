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
    raw = (clothing_type or "").strip().casefold()
    art = article_type.strip().casefold()
    if raw in {"tops", "top", "upper", "outerwear", "topwear"} or art in {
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
    if raw in {"bottoms", "bottom", "lower", "bottomwear"} or art in {
        "jeans",
        "trousers",
        "pants",
        "shorts",
        "skirts",
        "track pants",
        "leggings",
        "jeggings",
        "capris",
        "salwar",
        "patiala",
        "churidar",
    }:
        return "Bottoms"
    if raw in {"dresses", "dress", "full", "one_piece", "one-piece"} or art in {
        "dresses",
        "jumpsuit",
        "rompers",
        "clothing set",
        "kurta sets",
        "tracksuits",
    }:
        return "Dresses"
    return "Tops" if raw == "" else "Other"


def _isolate_rgb_background_to_rgba(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB flat-lay garment image without alpha into clean RGBA via border flood + GrabCut."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    border = max(2, min(h, w) // 25)
    border_pix = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pix, axis=0)
    dist = np.linalg.norm(lab - bg_median, axis=2)

    # Border-connected background region (also strips faint studio cast drop shadows on white backdrops)
    bg_is_white_studio = float(bg_median[0]) > 195.0 and float(
        np.hypot(bg_median[1] - 128.0, bg_median[2] - 128.0)
    ) < 10.0
    center_crop = lab[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    center_l = float(np.median(center_crop[:, :, 0]))
    center_chroma = float(
        np.percentile(np.hypot(center_crop[:, :, 1] - 128.0, center_crop[:, :, 2] - 128.0), 75)
    )

    if bg_is_white_studio and abs(float(bg_median[0]) - center_l) < 16.0 and center_chroma < 10.0:
        # White/light garment on white studio backdrop: combine tight border threshold + Canny contour + GrabCut
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 14, 42)
        edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)
        tight_bg = (dist < 8.0) & (edges == 0)
        _, labels = cv2.connectedComponents(tight_bg.astype(np.uint8), connectivity=4)
        border_labels = (
            set(np.unique(labels[0, :]))
            | set(np.unique(labels[-1, :]))
            | set(np.unique(labels[:, 0]))
            | set(np.unique(labels[:, -1]))
        )
        border_labels.discard(0)
        fg_mask = np.where(np.isin(labels, list(border_labels)), 0, 255).astype(np.uint8)
        fg_mask = cv2.morphologyEx(
            fg_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
    else:
        if bg_is_white_studio:
            chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
            if center_chroma > 14.0:
                bg_seed = (
                    (dist < 22.0)
                    | (
                        (chroma < 8.0)
                        & (lab[:, :, 0] > 95.0)
                        & (lab[:, :, 0] <= float(bg_median[0]) + 4.0)
                    )
                ).astype(np.uint8)
            else:
                bg_seed = (dist < 18.0).astype(np.uint8)
        else:
            bg_seed = (dist < 18.0).astype(np.uint8)

        _, labels = cv2.connectedComponents(bg_seed, connectivity=4)
        border_labels = (
            set(np.unique(labels[0, :]))
            | set(np.unique(labels[-1, :]))
            | set(np.unique(labels[:, 0]))
            | set(np.unique(labels[:, -1]))
        )
        border_labels.discard(0)
        fg_mask = np.where(np.isin(labels, list(border_labels)), 0, 255).astype(np.uint8)

    # Refine with elliptical morphology, keep largest component, and fill interior fabric holes
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_small)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    num_c, c_labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_c > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_mask = np.where(c_labels == largest, 255, 0).astype(np.uint8)

    # Fill interior holes completely enclosed inside the garment silhouette (e.g. white prints/buttons)
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        filled = np.zeros_like(fg_mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        fg_mask = filled

    # Fallback if nearly empty (e.g., garment fills entire frame)
    if float(np.count_nonzero(fg_mask)) / float(fg_mask.size) < 0.03:
        fg_mask = np.full((h, w), 255, dtype=np.uint8)

    # Subtle 1px edge feathering to prevent jagged borders
    alpha = cv2.GaussianBlur(fg_mask, (3, 3), 0.6)
    return np.dstack([rgb, alpha]).astype(np.uint8)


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

    for row_name, y_frac in row_specs:
        lx, rx, y = _row_span(alpha_bin, y_frac, x0, x1)
        cx = 0.5 * (lx + rx)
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

    # --- CASE A: Bottoms (Pants / Jeans / Trousers) -> pelvis + left_leg + right_leg ---
    if clothing_type == "Bottoms":
        crotch_y_px: int | None = None
        crotch_x_val = cx
        leg_rows: list[tuple[int, tuple[int, int], tuple[int, int]]] = []

        y_scan_start = int(round(y0 + 0.20 * gh))
        y_scan_end = int(round(y0 + 0.96 * gh))
        for yi in range(y_scan_start, min(h, y_scan_end), 2):
            runs = _find_horizontal_runs(alpha_bin[yi], min_len=min_run)
            if len(runs) >= 2:
                # Pick the two outermost runs (left leg, right leg)
                l_run, r_run = runs[0], runs[-1]
                if l_run[1] < r_run[0]:
                    if crotch_y_px is None:
                        crotch_y_px = yi
                        crotch_x_val = 0.5 * (l_run[1] + r_run[0])
                    leg_rows.append((yi, l_run, r_run))

        if crotch_y_px is None or len(leg_rows) < 6:
            return {}

        # Refine crotch_x from upper leg gap
        upper_gaps = [0.5 * (lr[1] + rr[0]) for _, lr, rr in leg_rows[: min(8, len(leg_rows))]]
        crotch_x = float(np.median(upper_gaps))
        crotch_y = float(crotch_y_px)

        def _leg_span_at(frac: float, side: str) -> tuple[float, float, float]:
            target_y = y0 + frac * gh
            nearest = min(leg_rows, key=lambda r: abs(r[0] - target_y))
            yi, lr, rr = nearest
            if side == "left":
                return float(lr[0]), float(lr[1]), float(yi)  # outer, inner, y
            return float(rr[1]), float(rr[0]), float(yi)  # outer, inner, y

        # Pelvis mask (top down to crotch + 12% overlap for zero inner-thigh gap)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        overlap_y = max(10.0, 0.11 * gh)
        pelvis_w = np.clip((crotch_y + overlap_y - yy) / max(6.0, 0.06 * gh), 0.0, 1.0)

        # Left & Right leg masks (start smoothly above crotch so hips/inner thighs never crack)
        leg_top_fade = np.clip((yy - (crotch_y - overlap_y)) / max(6.0, 0.07 * gh), 0.0, 1.0)
        left_side = np.clip((crotch_x + 6.0 - xx) / 5.0, 0.0, 1.0)
        right_side = np.clip((xx - (crotch_x - 6.0)) / 5.0, 0.0, 1.0)
        left_leg_w = leg_top_fade * left_side
        right_leg_w = leg_top_fade * right_side

        # Pelvis 6-pt mesh: waist (3) + hip/crotch (3)
        w_lx, w_rx, w_y = _row_span(alpha_bin.astype(np.uint8) * 255, 0.05, x0, x1)
        h_lx, h_rx, _ = _row_span(alpha_bin.astype(np.uint8) * 255, max(0.24, (crotch_y - y0) / gh), x0, x1)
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

        # Left & Right leg 6-pt bone meshes: upper thigh (2) -> knee (2) -> ankle hem (2)
        parts: dict[str, GarmentPart] = {
            "pelvis": GarmentPart(
                name="pelvis",
                rgba=_make_part_rgba(rgba, pelvis_w),
                control_points=pelvis_pts,
                z_order=1,
            )
        }
        crotch_frac = (crotch_y - y0) / gh
        knee_frac = min(0.80, crotch_frac + 0.50 * (0.96 - crotch_frac))
        for side, w_mask, h_outer in (
            ("left", left_leg_w, h_lx),
            ("right", right_leg_w, h_rx),
        ):
            kn_out, kn_in, kn_y = _leg_span_at(knee_frac, side)
            an_out, an_in, an_y = _leg_span_at(0.95, side)
            leg_pts = np.array(
                [
                    [h_outer, crotch_y],
                    [crotch_x, crotch_y],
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

    # --- CASE B: Long-Sleeve Tops / Outerwear -> torso + left_sleeve + right_sleeve ---
    if clothing_type in ("Tops", "Outerwear", "Other"):
        tri_rows: list[tuple[int, tuple[int, int], tuple[int, int], tuple[int, int]]] = []
        for frac in (0.76, 0.80, 0.84, 0.88, 0.91, 0.93, 0.95):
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
        y_armpit = y0 + 0.36 * gh

        # Measure full outer garment edges at shoulder (0.14), bicep (0.24), elbow (0.56), wrist cuff (bottom)
        a_u8 = alpha_bin.astype(np.uint8) * 255
        sh_lx, sh_rx, y_sh = _row_span(a_u8, 0.14, x0, x1)
        bi_lx, bi_rx, y_bi = _row_span(a_u8, 0.24, x0, x1)
        el_lx, el_rx, y_el = _row_span(a_u8, 0.56, x0, x1)
        wr_y_i, l_wr_run, _, r_wr_run = tri_rows[-1]
        y_wr = float(wr_y_i)

        # Build clean anatomical seam:
        # - Torso keeps the ENTIRE full shoulder-to-shoulder top cap [sh_lx..sh_rx] above armpit
        #   so collar + BOTH shoulders render in one continuous gap-free piece, tapering into [tx_l..tx_r] at armpit!
        # - Sleeves stay strictly outside [tx_l..tx_r] below armpit and extend generously inward behind
        #   the torso shoulder cap above armpit so rotating arms NEVER create a seam crack or shoulder gap.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        above_t = np.clip((y_armpit - yy) / max(10.0, y_armpit - y_sh), 0.0, 1.0)

        t_left_edge = tx_l + above_t * (sh_lx - tx_l)
        t_right_edge = tx_r + above_t * (sh_rx - tx_r)
        feather_px = max(5.0, 0.025 * torso_w)
        torso_w_mask = np.clip((xx - (t_left_edge - feather_px)) / (2.0 * feather_px), 0.0, 1.0) * np.clip(
            ((t_right_edge + feather_px) - xx) / (2.0 * feather_px), 0.0, 1.0
        )

        # Sleeves overlap slightly inside tx_l/tx_r below armpit and well behind shoulder cap above armpit
        ls_cut_x = tx_l + above_t * (0.24 * torso_w)
        ls_w_mask = np.clip((ls_cut_x + feather_px - xx) / (2.0 * feather_px), 0.0, 1.0)

        rs_cut_x = tx_r - above_t * (0.24 * torso_w)
        rs_w_mask = np.clip((xx - (rs_cut_x - feather_px)) / (2.0 * feather_px), 0.0, 1.0)

        # Torso 12-pt mesh: full shoulder cap at row 0, tapering into straight torso walls at rows 1..3
        torso_pts: list[list[float]] = [
            [sh_lx, y_sh],
            [torso_cx, y_sh],
            [sh_rx, y_sh],
        ]
        for frac in (0.38, 0.70, 0.96):
            yi = y0 + frac * gh
            torso_pts.extend([[tx_l, yi], [torso_cx, yi], [tx_r, yi]])

        # Sleeves 6-pt bone meshes: level horizontal pairs (bicep -> elbow -> wrist) — zero parallelogram ballooning!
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
                items.append(
                    GarmentItem(
                        product_id=pid,
                        product_name=pname,
                        target_category=str(rec.get("target_category", "Men")),
                        clothing_type=normalize_clothing_type(rec.get("clothing_type"), art),
                        article_type=art or "Tops",
                        color=str(rec.get("color", "Unknown")),
                        image_path=img_path,
                        is_hd=bool(rec.get("is_hd", is_hd_default)),
                        dataset_source=str(rec.get("dataset_source", "")),
                        sub_category=str(rec.get("sub_category", "")),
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

        arr = np.clip(image, 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
        if arr.shape[2] == 4:
            # Check if alpha actually isolates foreground; otherwise run background removal
            alpha_ch = arr[:, :, 3]
            if int(alpha_ch.min()) >= 250:
                rgba = _isolate_rgb_background_to_rgba(arr[:, :, :3])
            else:
                rgba = arr.copy()
        else:
            rgba = _isolate_rgb_background_to_rgba(arr)

        cropped = _crop_to_foreground(
            rgba,
            alpha_threshold=self.config.alpha_threshold,
            pad_ratio=self.config.crop_padding_ratio,
        )
        # Upscale very small thumbnails cleanly so downstream TPS / AI models receive usable resolution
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

        norm_type = normalize_clothing_type(clothing_type)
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
        return LoadedGarment(
            rgba=cropped,
            rgb=rgb,
            alpha_mask=alpha_mask,
            clothing_type=norm_type,
            anchors=anchors,
            control_points=ctrl_pts,
            control_labels=ctrl_labels,
            metadata=dict(metadata or {}),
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
