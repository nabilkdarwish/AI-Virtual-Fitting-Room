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

    # active backend
    active_backend: str = "tryon_refiner"
    checkpoint_path: Path = DEFAULT_REFINER_CHECKPOINT

    # hardware execution settings
    device: str = "auto"  # options: "auto", "cuda", "cpu"
    use_fp16: bool = True  # half-precision autocast on CUDA for speed & low VRAM
    enable_cpu_fallback: bool = True  # automatic CPU fallback if CUDA OOM or GPU unavailable
    min_free_vram_mb: float = 256.0  # minimum free GPU memory required before allocating CUDA tensors

    # model resolution & synthesis settings
    input_size: int = 192  # overridden automatically by checkpoint metadata when present
    output_size: tuple[int, int] | None = None  # none preserves person_image resolution (e.g. 512x512)
    shading_blend_weight: float = 0.35  # strength of neural LAB luminance fold/shadow transfer
    core_texture_fidelity: float = 0.86  # preserves sharp garment logos/patterns inside torso core
    preserve_mask_dilate_px: int = 5  # extra safety border around face, hair, neck, and hands

    # optional diffusion inpainting parameters (only used if active_backend == "sd_inpaint")
    diffusion_model_id: str = "runwayml/stable-diffusion-inpainting"
    num_inference_steps: int = 20
    guidance_scale: float = 7.5
    seed: int = 42


DEFAULT_MODEL_CONFIG = ModelConfig()
