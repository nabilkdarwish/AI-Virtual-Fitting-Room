"""
model_config.py - Centralized configuration and presets for 03_AI_Models.

Defines device selection (cuda/cpu/auto), half-precision dtype (fp16/bf16/fp32),
generation resolution, denoising steps, guidance scale, and CatVTON weight paths.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, replace
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_MODELS_CATVTON = os.path.abspath(
    os.path.join(_HERE, "..", "Models", "pretrained", "CatVTON")
)
_REPO_MODELS_CATVTON = os.path.abspath(
    os.path.join(
        _HERE, "..", "AI-Virtual-Fitting-Room", "Models", "pretrained", "CatVTON"
    )
)


def _default_catvton_dir() -> str:
    env_dir = os.environ.get("CATVTON_DIR")
    if env_dir:
        return env_dir
    for candidate in (
        os.path.join(_HERE, "CatVTON"),
        _PROJECT_MODELS_CATVTON,
        _REPO_MODELS_CATVTON,
        "/content/CatVTON",
    ):
        if os.path.isdir(candidate):
            return candidate
    return os.path.join(_HERE, "CatVTON")


VALID_DEVICES = ("auto", "cuda", "cpu")
VALID_DTYPES = ("fp16", "bf16", "fp32")
VALID_ATTN_VERSIONS = ("mix", "vitonhd", "dresscode")

PRESETS: dict[str, dict[str, Any]] = {
    "quality": {"resolution": (768, 1024), "steps": 50},
    "balanced": {"resolution": (512, 768), "steps": 30},
    "fast": {"resolution": (384, 512), "steps": 16},
}


@dataclass
class ModelConfig:
    """Configuration for VTON model loading, memory precision, and inference."""

    backend: str = "catvton"  # "catvton" (GPU diffusion) or "baseline" (CPU classical)
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    dtype: str = "fp16"  # "fp16" | "bf16" | "fp32"
    resolution: tuple[int, int] = (768, 1024)  # (width, height)
    steps: int = 30
    guidance_scale: float = 2.5
    seed: int | None = 42
    mask_dilate_px: int = 8
    allow_fallback: bool = True
    auto_download: bool = True

    # CatVTON repository & checkpoint locations (Hugging Face or local paths)
    catvton_dir: str = _default_catvton_dir()
    base_ckpt: str = os.environ.get(
        "CATVTON_BASE_CKPT", "booksforcharlie/stable-diffusion-inpainting"
    )
    attn_repo: str = os.environ.get("CATVTON_ATTN_REPO", "zhengchong/CatVTON")
    attn_version: str = "mix"  # "mix" | "vitonhd" | "dresscode"

    def __post_init__(self) -> None:
        self.resolution = (int(self.resolution[0]), int(self.resolution[1]))
        self.validate()

    def validate(self) -> ModelConfig:
        """Validate all config fields and raise ValueError on invalid values."""
        if self.device not in VALID_DEVICES:
            raise ValueError(
                f"Unsupported device '{self.device}'. Choose from {VALID_DEVICES}."
            )
        if self.dtype not in VALID_DTYPES:
            raise ValueError(
                f"Unsupported dtype '{self.dtype}'. Choose from {VALID_DTYPES}."
            )
        if self.attn_version not in VALID_ATTN_VERSIONS:
            raise ValueError(
                f"Unsupported attn_version '{self.attn_version}'. Choose from {VALID_ATTN_VERSIONS}."
            )
        w, h = self.resolution
        if w <= 0 or h <= 0:
            raise ValueError(
                f"resolution must be positive (width, height), got {self.resolution}."
            )
        if w % 8 != 0 or h % 8 != 0:
            raise ValueError(
                f"resolution dimensions must be divisible by 8, got {self.resolution}."
            )
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}.")
        if self.guidance_scale < 0.0:
            raise ValueError(f"guidance_scale must be >= 0, got {self.guidance_scale}.")
        if self.mask_dilate_px < 0:
            raise ValueError(f"mask_dilate_px must be >= 0, got {self.mask_dilate_px}.")
        return self

    def resolved_device(self) -> str:
        """Resolve 'auto' to 'cuda' if a CUDA GPU is available, otherwise 'cpu'."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def with_preset(self, preset: str) -> ModelConfig:
        """Return a new ModelConfig with resolution and steps from PRESETS[preset]."""
        key = preset.strip().lower()
        if key not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}.")
        return replace(self, **PRESETS[key])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = ModelConfig()
