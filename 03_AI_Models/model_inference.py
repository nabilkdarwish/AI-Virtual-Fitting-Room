"""
model_inference.py - Forward pass execution (CatVTON FP16 + CPU classical baseline) and profiling.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from model_config import ModelConfig
from PIL import Image, ImageFilter

T = TypeVar("T")


def timed(
    fn: Callable[..., T], *args: Any, **kwargs: Any
) -> tuple[T, float, float | None]:
    """
    Execute `fn(*args, **kwargs)` and measure `(result, elapsed_seconds, peak_gpu_mb)`.

    `peak_gpu_mb` is `None` when PyTorch/CUDA is unavailable.
    """
    torch_mod = None
    has_cuda = False
    try:
        import torch

        torch_mod = torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        pass

    if has_cuda and torch_mod is not None:
        torch_mod.cuda.reset_peak_memory_stats()
        torch_mod.cuda.synchronize()

    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    if has_cuda and torch_mod is not None:
        torch_mod.cuda.synchronize()
    dt = time.perf_counter() - t0

    peak_mb: float | None = None
    if has_cuda and torch_mod is not None:
        peak_mb = round(torch_mod.cuda.max_memory_allocated() / 1e6, 2)

    return result, round(dt, 4), peak_mb


def catvton_infer(
    pipeline: Any,
    person: Image.Image,
    garment: Image.Image,
    mask: Image.Image,
    cfg: ModelConfig,
) -> Image.Image:
    """Run CatVTON diffusion forward pass with half-precision memory optimization."""
    import torch

    device = cfg.resolved_device()
    dtype = cfg.dtype
    if dtype == "bf16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        dtype = "fp16"
    tdt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]

    generator = None
    if cfg.seed is not None:
        generator = torch.Generator(device=device).manual_seed(int(cfg.seed))

    width, height = cfg.resolution
    call_kwargs: dict[str, Any] = {
        "image": person,
        "condition_image": garment,
        "mask": mask,
        "num_inference_steps": int(cfg.steps),
        "guidance_scale": float(cfg.guidance_scale),
        "height": int(height),
        "width": int(width),
    }
    if generator is not None:
        call_kwargs["generator"] = generator

    with torch.inference_mode():
        if device == "cuda" and tdt in (torch.float16, torch.bfloat16):
            with torch.autocast(device_type="cuda", dtype=tdt):
                output = pipeline(**call_kwargs)
        else:
            output = pipeline(**call_kwargs)

    if hasattr(output, "images"):
        out_img = output.images[0]
    elif isinstance(output, (list, tuple)):
        out_img = output[0]
    else:
        out_img = output

    if isinstance(out_img, np.ndarray):
        out_img = Image.fromarray(np.clip(out_img, 0, 255).astype(np.uint8))
    return out_img.convert("RGB")


def _extract_garment_fg(garment_arr: np.ndarray) -> np.ndarray:
    """Estimate foreground mask [0..1] for a garment on a plain/light background."""
    h, w = garment_arr.shape[:2]
    border = np.concatenate(
        [
            garment_arr[0, :, :],
            garment_arr[-1, :, :],
            garment_arr[:, 0, :],
            garment_arr[:, -1, :],
        ],
        axis=0,
    ).astype(np.float32)
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(
        garment_arr.astype(np.float32) - bg_color[None, None, :], axis=2
    )
    fg = (dist > 22.0).astype(np.float32)

    # Fallback if background removal leaves almost nothing
    if float(fg.mean()) < 0.02:
        fg = np.ones((h, w), dtype=np.float32)
    return fg


def baseline_tryon(
    person: Image.Image,
    garment: Image.Image,
    mask: Image.Image,
) -> Image.Image:
    """
    Fast CPU classical fallback try-on.

    Fits the extracted garment foreground into the `clothing_mask` bounding box,
    adapts brightness gently to match the person's scene, and composites with
    feathered mask edges.
    """
    person_rgb = person.convert("RGB")
    garment_rgb = garment.convert("RGB")
    mask_l = mask.convert("L")

    person_arr = np.asarray(person_rgb, dtype=np.float32)
    garment_arr = np.asarray(garment_rgb, dtype=np.uint8)
    mask_arr = np.asarray(mask_l, dtype=np.float32) / 255.0

    ys, xs = np.where(mask_arr > 0.5)
    if len(xs) == 0 or len(ys) == 0:
        return person_rgb.copy()

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)

    fg_mask = _extract_garment_fg(garment_arr)
    gys, gxs = np.where(fg_mask > 0.5)
    if len(gxs) > 0 and len(gys) > 0:
        gx0, gx1 = int(gxs.min()), int(gxs.max()) + 1
        gy0, gy1 = int(gys.min()), int(gys.max()) + 1
        crop_rgb = garment_rgb.crop((gx0, gy0, gx1, gy1))
        crop_alpha = Image.fromarray(
            (fg_mask[gy0:gy1, gx0:gx1] * 255.0).astype(np.uint8), mode="L"
        )
    else:
        crop_rgb = garment_rgb
        crop_alpha = Image.new("L", garment_rgb.size, 255)

    res_lanczos = getattr(Image, "Resampling", Image).LANCZOS
    res_bilinear = getattr(Image, "Resampling", Image).BILINEAR
    warped_garment = crop_rgb.resize((bw, bh), resample=res_lanczos)
    warped_alpha = crop_alpha.resize((bw, bh), resample=res_bilinear)

    warped_arr = np.asarray(warped_garment, dtype=np.float32)
    fg_alpha = np.asarray(warped_alpha, dtype=np.float32) / 255.0

    # Mild luminance harmonization with the person frame around the mask
    person_luma = float(np.mean(person_arr)) + 1e-6
    garment_luma = (
        float(np.mean(warped_arr[fg_alpha > 0.5]))
        if np.any(fg_alpha > 0.5)
        else person_luma
    )
    gain = float(
        np.clip(
            (0.75 * garment_luma + 0.25 * person_luma) / max(garment_luma, 1.0),
            0.75,
            1.30,
        )
    )
    warped_arr = np.clip(warped_arr * gain, 0.0, 255.0)

    # Feather the region mask for smooth transition
    soft_mask_pil = mask_l.filter(ImageFilter.GaussianBlur(radius=3.0))
    soft_mask = np.asarray(soft_mask_pil, dtype=np.float32) / 255.0
    region_mask = soft_mask[y0:y1, x0:x1] * fg_alpha

    out = person_arr.copy()
    alpha_3 = region_mask[:, :, None]
    out[y0:y1, x0:x1] = warped_arr * alpha_3 + out[y0:y1, x0:x1] * (1.0 - alpha_3)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
