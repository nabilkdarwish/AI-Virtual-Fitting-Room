"""Central configuration for 04_Virtual_TryOn (garment loading, alignment, warping, AI handoff)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
CATALOG_DIR = PROJECT_ROOT / "Dataset" / "Catalog"
CATALOG_METADATA_PATH = CATALOG_DIR / "catalog_metadata.json"
HD_CATALOG_METADATA_PATH = CATALOG_DIR / "HD_Studio" / "hd_studio_catalog.json"

# article types excluded by default to keep the catalog modest and presentation-safe
EXCLUDED_ARTICLE_TYPES: frozenset[str] = frozenset(
    {
        "babydolls",
        "bath robe",
        "bikini",
        "boxers",
        "bra",
        "briefs",
        "camisoles",
        "innerwear",
        "innerwear vests",
        "lingerie",
        "loungewear",
        "night suits",
        "nightdress",
        "robe",
        "shapewear",
        "stockings",
        "swimwear",
        "trunk",
    }
)

EXCLUDED_NAME_KEYWORDS: tuple[str, ...] = (
    "bikini",
    "boxer",
    "bra ",
    "brief",
    "innerwear",
    "lingerie",
    "nightdress",
    "nightie",
    "panty",
    "panties",
    "swimwear",
    "swimsuit",
    "thong",
    "underwear",
)


@dataclass(frozen=True)
class TryOnConfig:
    """Immutable configuration controlling garment loading, body alignment, and cloth warping."""

    # catalog paths & filtering
    catalog_dir: Path = CATALOG_DIR
    catalog_metadata_path: Path = CATALOG_METADATA_PATH
    hd_catalog_metadata_path: Path = HD_CATALOG_METADATA_PATH
    enforce_modesty_filter: bool = True

    # garment alpha isolation & cropping
    alpha_threshold: int = 20
    crop_padding_ratio: float = 0.04
    min_garment_dim: int = 32

    # anatomical alignment ratios for Tops / Outerwear (relative to shoulder width & torso height)
    top_shoulder_expand_ratio: float = 1.38
    top_collar_lift_ratio: float = 0.20
    top_hem_drop_ratio: float = 0.24
    top_waist_expand_ratio: float = 1.24
    closeup_torso_height_ratio: float = 1.45

    # anatomical alignment ratios for Dresses / One-piece
    dress_hem_drop_ratio: float = 1.35
    dress_hem_expand_ratio: float = 1.50

    # anatomical alignment ratios for Bottoms
    bottom_waist_expand_ratio: float = 1.22
    bottom_waist_lift_ratio: float = 0.08
    bottom_length_ratio: float = 1.45

    # geometric warping
    default_warp_mode: str = "tps"  # options: "tps", "perspective", "affine"
    tps_regularization: float = 1e-3
    tps_grid_stride: int = 4  # coarse displacement grid stride (4px) for <6ms real-time TPS remap
    aligned_rgb_background: tuple[int, int, int] = (255, 255, 255)

    # temporal smoothing for live video alignment stability
    alignment_smoothing_alpha: float = 0.55  # EMA weight on current frame (1.0 = no smoothing)
    max_rotation_deg: float = 40.0

    # engine, Rendering & Full-Resolution Camera Compositing
    work_resolution: int = 384  # live working resolution for fast TPS + CUDA FP16 inference
    async_mask_resolution: int = 256  # native MediaPipe Multiclass resolution for background worker
    render_unsharp_amount: float = 0.22  # subtle fabric texture crispness strictly inside garment mask
    compositor_edge_feather_px: int = 3  # seamless anti-aliased blending back onto HD camera frame
    compositor_temporal_alpha: float = 0.78  # gentle temporal polish on garment zone only (1.0 = off)
    enable_ai_refiner: bool = True  # use 03_AI_Models GPU FP16 refiner by default (fallback: geometric)


DEFAULT_TRYON_CONFIG = TryOnConfig()
