"""
model_interface.py - THE function the rest of the project calls. Hides everything else.

Direct Python API:
    from model_interface import virtual_try_on
    image = virtual_try_on(person_image, garment_image, clothing_mask)

Team Integration API (used by `04_Virtual_TryOn/tryon_engine.py` `_AIModelBridge`):
    from model_interface import run_tryon, VTONModelInterface
    rgb_array = run_tryon(
        agnostic_image=agnostic_rgb,
        garment_image=garment_rgb,
        agnostic_mask=agnostic_mask,
        person_image=person_rgb,
    )

Input contract (see preprocessing.py):
  person_image  : PIL / numpy uint8 HxWx3, RGB (person with the background removed or not - both work)
  garment_image : PIL / numpy uint8 hxwx3, RGB, garment on a plain background
  clothing_mask : PIL / numpy HxW, same size as the person; WHITE (255 or 1) = old garment to replace
Output:
  virtual_try_on(...) -> PIL.Image RGB at cfg.resolution (default 768x1024).
  run_tryon(...)      -> np.ndarray (H, W, 3) uint8 RGB matching the input person resolution.

CatVTON does not need garment warping or body keypoints; extra inputs from teammates are not used.
Swap the model by registering a backend (model_manager.register_backend) and passing backend="name".
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from model_config import DEFAULT_CONFIG, PRESETS, ModelConfig
from model_manager import ModelManager, gpu_info, register_backend
from model_preprocessing import TryOnInputError

__all__ = [
    "PRESETS",
    "ModelConfig",
    "ModelInterface",
    "TryOnInputError",
    "VTONModelInterface",
    "get_manager",
    "gpu_info",
    "register_backend",
    "reset_manager",
    "run_tryon",
    "virtual_try_on",
]

_manager: ModelManager | None = None


def get_manager(cfg: ModelConfig | None = None) -> ModelManager:
    """Singleton manager: the model is loaded once and reused for every request."""
    global _manager
    if _manager is None:
        _manager = ModelManager(cfg or DEFAULT_CONFIG)
    elif cfg is not None:
        _manager.cfg = cfg
    return _manager


def reset_manager() -> None:
    """Unload any cached model weights and reset the singleton manager."""
    global _manager
    if _manager is not None:
        _manager.shutdown()
        _manager = None


def _build_effective_config(
    base_cfg: ModelConfig,
    *,
    backend: str | None = None,
    preset: str | None = None,
    overrides: dict | None = None,
) -> ModelConfig:
    cfg = base_cfg
    if preset:
        cfg = cfg.with_preset(preset)
    if backend:
        cfg = replace(cfg, backend=backend)
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg.validate()


def virtual_try_on(
    person_image,
    garment_image,
    clothing_mask,
    backend: str | None = None,
    preset: str | None = None,
    return_info: bool = False,
    **overrides,
):
    """
    Generate a virtual try-on result.

    backend : "catvton" (GPU), "baseline" (CPU, instant; good for UI development), or "auto".
    preset  : "quality" | "balanced" | "fast" (resolution/steps). Or pass steps=..., resolution=(w, h) in **overrides.
    return_info=True -> (image, info) where info has backend_used, seconds, peak_gpu_MB, fallback_reason.
    Raises TryOnInputError for bad inputs. Without a usable GPU it falls back to the baseline and says so in info.
    """
    mgr = get_manager()
    cfg = _build_effective_config(
        mgr.cfg, backend=backend, preset=preset, overrides=overrides
    )
    img, info = mgr.run(
        person_image, garment_image, clothing_mask, cfg, restore_orig_size=False
    )
    return (img, info) if return_info else img


def run_tryon(
    person_image=None,
    garment_image=None,
    clothing_mask=None,
    *,
    agnostic_image=None,
    agnostic_mask=None,
    backend: str | None = None,
    preset: str | None = None,
    **overrides,
) -> np.ndarray:
    """
    Unified numpy entrypoint compatible with `04_Virtual_TryOn/tryon_engine.py` (`_AIModelBridge`).

    Accepts either `(person_image, garment_image, clothing_mask)` or
    `(agnostic_image, garment_image, agnostic_mask, person_image)` and returns
    a `(H, W, 3)` `uint8` RGB numpy array restored to the input person image size.
    """
    target_person = person_image if person_image is not None else agnostic_image
    target_mask = clothing_mask if clothing_mask is not None else agnostic_mask

    mgr = get_manager()
    cfg = _build_effective_config(
        mgr.cfg, backend=backend, preset=preset, overrides=overrides
    )
    img, _ = mgr.run(
        target_person, garment_image, target_mask, cfg, restore_orig_size=True
    )
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


class VTONModelInterface:
    """Class-based wrapper exposed for `04_Virtual_TryOn` / external callers."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or DEFAULT_CONFIG
        get_manager(self.config)

    def infer(
        self,
        agnostic_image=None,
        garment_image=None,
        agnostic_mask=None,
        person_image=None,
        clothing_mask=None,
        backend: str | None = None,
        preset: str | None = None,
        **overrides,
    ) -> np.ndarray:
        return run_tryon(
            person_image=person_image,
            garment_image=garment_image,
            clothing_mask=clothing_mask,
            agnostic_image=agnostic_image,
            agnostic_mask=agnostic_mask,
            backend=backend or self.config.backend,
            preset=preset,
            **overrides,
        )

    predict = infer
    generate = infer
    run = infer


ModelInterface = VTONModelInterface
