"""Configuration dataclasses and presets for the 04_Virtual_TryOn engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
DEFAULT_CATALOG_DIR = PROJECT_ROOT / "Dataset" / "Catalog"
DEFAULT_PRETRAINED_DIR = PROJECT_ROOT / "Models" / "pretrained"
DEFAULT_POSE_LANDMARKER_FULL_TASK = DEFAULT_PRETRAINED_DIR / "pose_landmarker_full.task"
DEFAULT_POSE_LANDMARKER_TASK = (
    DEFAULT_POSE_LANDMARKER_FULL_TASK
    if DEFAULT_POSE_LANDMARKER_FULL_TASK.is_file()
    else DEFAULT_PRETRAINED_DIR / "pose_landmarker_lite.task"
)
DEFAULT_MULTICLASS_SEG_MODEL = DEFAULT_PRETRAINED_DIR / "selfie_multiclass_256x256.tflite"
DEFAULT_NEURAL_REFINER_CKPT = PROJECT_ROOT / "Models" / "checkpoints" / "tryon_refiner_best.pt"

VALID_WARPING_METHODS = ("tps", "perspective", "affine")
VALID_BLEND_MODES = ("feathered", "alpha", "seamless")
VALID_ENGINE_MODES = ("auto", "neural", "fast_warp", "ai_enhanced")
VALID_BG_REMOVAL_METHODS = ("auto", "border_flood", "grabcut", "alpha_only")


@dataclass
class TryOnConfig:
    """Centralized configuration for garment loading, alignment, warping, rendering, and compositing."""

    # Working resolution (matches 02_Image_Processing default 512x512)
    processing_width: int = 512
    processing_height: int = 512
    restore_original_resolution: bool = True

    # Garment loading & background removal
    bg_removal_method: str = "auto"  # "auto", "border_flood", "grabcut", "alpha_only"
    bg_lab_distance_threshold: float = 22.0
    bg_grabcut_iterations: int = 3
    garment_alpha_feather_kernel: int = 5
    garment_crop_padding_px: int = 6
    garment_cache_size: int = 16

    # Garment-to-body alignment ratios (relative to shoulder width & torso height)
    top_width_scale: float = 1.52
    top_height_scale: float = 1.24
    outerwear_width_scale: float = 1.64
    outerwear_height_scale: float = 1.32
    dress_width_scale: float = 1.56
    dress_height_scale: float = 2.05
    bottom_width_scale: float = 1.38
    bottom_height_scale: float = 1.45
    collar_above_shoulder_ratio: float = 0.19
    hem_below_hip_ratio: float = 0.16
    max_rotation_deg: float = 35.0
    min_shoulder_width_px: float = 24.0
    fit_scale_multiplier: float = 1.0
    vertical_offset_ratio: float = 0.0

    # Temporal stabilization for live mirror smoothness (0 < alpha <= 1; 1 = no smoothing)
    alignment_smoothing_alpha: float = 0.45
    enable_temporal_smoothing: bool = True

    # Geometric warping ("tps", "perspective", "affine")
    warping_method: str = "tps"
    tps_regularization: float = 0.05
    tps_grid_size: int = 64  # Coarse TPS displacement grid upsampled cleanly for real-time FPS

    # Photometric rendering (illumination matching & 3D cylindrical torso shading)
    enable_lighting_match: bool = True
    lighting_match_strength: float = 0.45
    color_tint_strength: float = 0.12
    min_lighting_gain: float = 0.68
    max_lighting_gain: float = 1.35
    enable_body_shading: bool = True
    body_shading_strength: float = 0.22
    enable_contact_shadow: bool = True
    contact_shadow_strength: float = 0.18
    contact_shadow_radius: int = 13

    # Occlusion-aware compositing
    blend_mode: str = "feathered"  # "feathered", "alpha", "seamless"
    edge_feather_kernel: int = 7
    edge_feather_sigma: float = 2.0
    preserve_mask_feather_kernel: int = 7
    preserve_mask_dilate_px: int = 2
    constrain_to_person_silhouette: bool = True
    person_silhouette_margin_ratio: float = 0.14
    soften_residual_old_clothing: bool = True

    # Integrated pipeline orchestration (Modules 01, 02, 03, Neural Refiner)
    engine_mode: str = "auto"  # "auto", "neural", "fast_warp", "ai_enhanced"
    enable_image_processing: bool = True
    segmentation_method: str | None = None  # None -> use 02_Image_Processing default
    mirror_webcam_frames: bool = True
    pose_landmarker_model_path: str = str(DEFAULT_POSE_LANDMARKER_TASK)
    neural_checkpoint_path: str = str(DEFAULT_NEURAL_REFINER_CKPT)

    def validate(self) -> TryOnConfig:
        """Validate all numeric bounds and enum options."""
        if self.processing_width <= 0 or self.processing_height <= 0:
            raise ValueError("processing_width and processing_height must be positive.")
        if self.bg_removal_method not in VALID_BG_REMOVAL_METHODS:
            raise ValueError(
                f"Unsupported bg_removal_method '{self.bg_removal_method}'. "
                f"Choose from {VALID_BG_REMOVAL_METHODS}."
            )
        if self.warping_method not in VALID_WARPING_METHODS:
            raise ValueError(
                f"Unsupported warping_method '{self.warping_method}'. "
                f"Choose from {VALID_WARPING_METHODS}."
            )
        if self.blend_mode not in VALID_BLEND_MODES:
            raise ValueError(
                f"Unsupported blend_mode '{self.blend_mode}'. "
                f"Choose from {VALID_BLEND_MODES}."
            )
        if self.engine_mode not in VALID_ENGINE_MODES:
            raise ValueError(
                f"Unsupported engine_mode '{self.engine_mode}'. "
                f"Choose from {VALID_ENGINE_MODES}."
            )
        if not (0.0 < self.alignment_smoothing_alpha <= 1.0):
            raise ValueError("alignment_smoothing_alpha must be in (0.0, 1.0].")
        if self.tps_grid_size < 16:
            raise ValueError("tps_grid_size must be >= 16.")
        if self.fit_scale_multiplier <= 0.0:
            raise ValueError("fit_scale_multiplier must be positive.")
        if not (0.0 <= self.lighting_match_strength <= 1.0):
            raise ValueError("lighting_match_strength must be in [0.0, 1.0].")
        if not (0.0 <= self.body_shading_strength <= 1.0):
            raise ValueError("body_shading_strength must be in [0.0, 1.0].")
        return self

    def get_scale_factors(self, clothing_type: str) -> tuple[float, float]:
        """Return (width_scale, height_scale) tuned for the garment category."""
        normalized = (clothing_type or "Tops").strip().lower()
        if "outer" in normalized or "jacket" in normalized or "coat" in normalized:
            w_scale, h_scale = self.outerwear_width_scale, self.outerwear_height_scale
        elif "dress" in normalized:
            w_scale, h_scale = self.dress_width_scale, self.dress_height_scale
        elif "bottom" in normalized or "pant" in normalized or "jean" in normalized:
            w_scale, h_scale = self.bottom_width_scale, self.bottom_height_scale
        else:
            w_scale, h_scale = self.top_width_scale, self.top_height_scale
        return w_scale * self.fit_scale_multiplier, h_scale * self.fit_scale_multiplier

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_TRYON_CONFIG = TryOnConfig().validate()
REALTIME_TRYON_CONFIG = TryOnConfig(
    warping_method="tps",
    tps_grid_size=48,
    blend_mode="feathered",
    alignment_smoothing_alpha=0.40,
).validate()
HIGH_QUALITY_TRYON_CONFIG = TryOnConfig(
    warping_method="tps",
    tps_grid_size=96,
    blend_mode="feathered",
    enable_lighting_match=True,
    enable_body_shading=True,
    enable_contact_shadow=True,
).validate()
