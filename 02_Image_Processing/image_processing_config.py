"""Configuration constants and defaults for the 02_Image_Processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
PRETRAINED_MODELS_DIR = PROJECT_ROOT / "Models" / "pretrained"

DEFAULT_MULTICLASS_MODEL_PATH = PRETRAINED_MODELS_DIR / "selfie_multiclass_256x256.tflite"
DEFAULT_BINARY_MODEL_PATH = PRETRAINED_MODELS_DIR / "selfie_segmenter.tflite"


@dataclass(frozen=True)
class ImageProcessingConfig:
    """Central configuration for image preprocessing, segmentation, and masking."""

    # standard dimensions (width, height) for the real-time virtual mirror pipeline
    target_width: int = 512
    target_height: int = 512
    padding_color: tuple[int, int, int] = (0, 0, 0)

    # denoising & lighting enhancement
    denoise_method: str = "bilateral"  # options: "bilateral", "gaussian", "none"
    bilateral_d: int = 7
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    gaussian_kernel_size: int = 5

    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    gamma: float = 1.0

    # human segmentation ("mediapipe", "mediapipe_binary", "grabcut", "otsu")
    human_seg_method: str = "mediapipe"
    human_seg_threshold: float = 0.5
    min_person_area_ratio: float = 0.002
    grabcut_iterations: int = 3
    multiclass_model_path: str = str(DEFAULT_MULTICLASS_MODEL_PATH)
    binary_model_path: str = str(DEFAULT_BINARY_MODEL_PATH)

    # body parsing & skin protection (YCrCb skin range + pose geometry)
    skin_ycrcb_lower: tuple[int, int, int] = (0, 133, 77)
    skin_ycrcb_upper: tuple[int, int, int] = (255, 173, 127)
    head_top_margin_ratio: float = 0.55
    hand_radius_ratio: float = 0.14
    forearm_thickness_ratio: float = 0.11

    # multi-mask & outfit structure settings (upper / lower / full one-piece)
    default_two_piece_target: str = "upper"  # options: "upper", "lower" (full mask is never applied to 2-piece)
    garment_mode: str = "auto"  # options: "auto", "one_piece", "two_piece"
    one_piece_color_dist_threshold: float = 36.0
    one_piece_seam_score_threshold: float = 48.0
    adaptive_body_scale: bool = True
    max_interior_other_hole_px: int = 900

    # clothing segmentation & agnostic mask generation
    torso_width_pad_ratio: float = 0.18
    torso_bottom_pad_ratio: float = 0.12
    agnostic_fill_color: tuple[int, int, int] = (128, 128, 128)

    # morphological mask refinement & edge feathering
    morph_open_kernel_size: int = 5
    morph_close_kernel_size: int = 9
    clothing_dilate_kernel_size: int = 5
    clothing_dilate_iterations: int = 1
    feather_blur_kernel_size: int = 7
    feather_sigma: float = 2.0


DEFAULT_CONFIG = ImageProcessingConfig()
VTON_HIGHRES_CONFIG = ImageProcessingConfig(target_width=384, target_height=512)
