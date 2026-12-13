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
        return LoadedGarment(
            rgba=cropped,
            rgb=rgb,
            alpha_mask=alpha_mask,
            clothing_type=norm_type,
            anchors=anchors,
            control_points=ctrl_pts,
            control_labels=ctrl_labels,
            metadata=dict(metadata or {}),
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
