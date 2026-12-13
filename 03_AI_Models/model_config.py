"""Central configuration for 03_AI_Models (device selection, FP16 precision, VRAM guards, paths)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
MODELS_DIR = PROJECT_ROOT / "Models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
PRETRAINED_DIR = MODELS_DIR / "pretrained"
EXPERIMENTS_DIR = MODULE_DIR / "experiments"

DEFAULT_REFINER_CHECKPOINT = CHECKPOINTS_DIR / "tryon_refiner_best.pt"


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration controlling VTON model loading, inference precision, and safety limits."""

    # Active backend ("tryon_refiner" for real-time GPU/CPU neural synthesis, or "sd_inpaint" optional)
    active_backend: str = "tryon_refiner"
    checkpoint_path: Path = DEFAULT_REFINER_CHECKPOINT

    # Hardware execution settings
    device: str = "auto"  # Options: "auto", "cuda", "cpu"
    use_fp16: bool = True  # Half-precision autocast on CUDA for speed & low VRAM
    enable_cpu_fallback: bool = True  # Automatic CPU fallback if CUDA OOM or GPU unavailable
    min_free_vram_mb: float = 256.0  # Minimum free GPU memory required before allocating CUDA tensors

    # Model resolution & synthesis settings
    input_size: int = 192  # Overridden automatically by checkpoint metadata when present
    output_size: tuple[int, int] | None = None  # None preserves person_image resolution (e.g. 512x512)
    shading_blend_weight: float = 0.35  # Strength of neural LAB luminance fold/shadow transfer
    core_texture_fidelity: float = 0.86  # Preserves sharp garment logos/patterns inside torso core
    preserve_mask_dilate_px: int = 5  # Extra safety border around face, hair, neck, and hands

    # Optional diffusion inpainting parameters (only used if active_backend == "sd_inpaint")
    diffusion_model_id: str = "runwayml/stable-diffusion-inpainting"
    num_inference_steps: int = 20
    guidance_scale: float = 7.5
    seed: int = 42


DEFAULT_MODEL_CONFIG = ModelConfig()
