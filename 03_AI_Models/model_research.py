"""
model_research.py - documented comparison of the candidate Virtual Try-On models.

HONESTY RULES
  * "source" says where a fact came from. Facts with source "NOT VERIFIED" were not checked in this project.
  * "measured" is filled ONLY from our own runs (evaluation/summary.csv) via load_measured(); never from papers.
  * "tested_by_us" stays False until a model really ran on our hardware/Colab.
"""

from __future__ import annotations

import os
from typing import Any

SELECTION_RULE = (
    "Fixed BEFORE seeing results: choose the model with the lowest latency that still gives acceptable visual quality "
    "(no broken hands/sleeves on the paired test subset) and fits a 15 GB T4 (ideally a 6 GB laptop GPU at reduced resolution). "
    "A live mirror needs speed, so latency has a high weight."
)

MODELS: list[dict[str, Any]] = [
    dict(
        name="CatVTON",
        type="diffusion (Stable Diffusion 1.5 inpainting backbone, person+garment concatenated spatially)",
        inputs="person image + garment image + binary mask (no pose / DensePose / text at inference)",
        reported_vram="~5.9 GB at 1024x768 (authors' paper, Table 2); README says < 8 GB",
        reported_quality="VITON-HD paired: SSIM 0.8704, LPIPS 0.0565, FID 5.425 (authors' paper, Table 1) - NOT our numbers",
        license="CC BY-NC-SA 4.0 (non-commercial)",
        integration="easy: matches our 02_Image_Processing agnostic mask interface; code cloned from the authors' HF Space",
        fit_for_project="Primary AI model (selected for lowest parameter/VRAM overhead among diffusion VTON models)",
        source="arXiv:2407.15886 + HF page zhengchong/CatVTON (read during this project)",
        tested_by_us=False,
    ),
    dict(
        name="IDM-VTON",
        type="diffusion (SDXL-based, garment encoder + IP-Adapter)",
        inputs="person image (768x1024) + agnostic mask + DensePose map + garment image (+ text description)",
        reported_vram="not stated in the README; needs several checkpoints (DensePose, human parsing, OpenPose)",
        reported_quality="see paper (arXiv:2403.05139) - not copied here",
        license="CC BY-NC-SA 4.0 (non-commercial)",
        integration="harder: DensePose (Detectron2) per person image; our teammate's MediaPipe keypoints cannot replace it",
        fit_for_project="Alternative offline high-quality candidate (too heavy for 6 GB laptop GPU)",
        source="github.com/yisol/IDM-VTON README (read during this project)",
        tested_by_us=False,
    ),
    dict(
        name="VITON-HD / HR-VITON (GAN-based)",
        type="GAN with warping + alias generator",
        inputs="person, garment, pose, parsing, agnostic image (more preprocessing than CatVTON)",
        reported_vram="NOT VERIFIED",
        reported_quality="NOT VERIFIED",
        license="NOT VERIFIED (VITON-HD data: CC BY-NC 4.0)",
        integration="NOT VERIFIED",
        fit_for_project="Reference classical GAN architecture (requires extra CIHP/LIP parsing & OpenPose inputs)",
        source="NOT VERIFIED - fill from the papers before citing",
        tested_by_us=False,
    ),
    dict(
        name="Baseline (CPU Classical Try-On)",
        type="non-generative CPU fallback (foreground extraction + bbox fit + luminance match + feathered blend)",
        inputs="person image + garment image + binary mask",
        reported_vram="0 GB VRAM (CPU only)",
        reported_quality="NOT VERIFIED (measured locally via model_evaluation.py)",
        license="Project internal",
        integration="built-in fallback in model_inference.py for CPU/laptop demo when CUDA is unavailable",
        fit_for_project="Real-time/CPU fallback alongside Module 04 TPS warping",
        source="Implemented in 03_AI_Models/model_inference.py",
        tested_by_us=False,
    ),
]


def get_system_hardware_profile() -> dict[str, Any]:
    """Inspect local CPU/GPU capabilities to check VRAM readiness against model requirements."""
    profile: dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_gb": 0.0,
        "vram_free_gb": 0.0,
    }
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            profile["cuda_available"] = True
            profile["gpu_name"] = torch.cuda.get_device_name(0)
            profile["vram_total_gb"] = round(total / 1e9, 2)
            profile["vram_free_gb"] = round(free / 1e9, 2)
    except ImportError:
        pass
    return profile


def recommend_backend(profile: dict[str, Any] | None = None) -> dict[str, str]:
    """Recommend backend and preset based on hardware profile and SELECTION_RULE."""
    hw = profile or get_system_hardware_profile()
    if not hw.get("cuda_available"):
        return {
            "backend": "baseline",
            "preset": "fast",
            "reason": "No CUDA GPU detected; use CPU baseline (or Module 04 fast TPS warping).",
        }
    vram_gb = float(hw.get("vram_total_gb", 0.0))
    if vram_gb >= 12.0:
        return {
            "backend": "catvton",
            "preset": "quality",
            "reason": f"{hw.get('gpu_name')} ({vram_gb} GB VRAM) supports CatVTON at 768x1024.",
        }
    if vram_gb >= 6.0:
        return {
            "backend": "catvton",
            "preset": "balanced",
            "reason": f"{hw.get('gpu_name')} ({vram_gb} GB VRAM) fits CatVTON at balanced/fast resolution.",
        }
    return {
        "backend": "catvton",
        "preset": "fast",
        "reason": f"Low VRAM ({vram_gb} GB); use fast preset with allow_fallback=True.",
    }


def load_measured(summary_csv: str):
    """Attach OUR measured numbers (from model_evaluation.py) to the table."""
    import pandas as pd

    df = pd.read_csv(summary_csv, index_col=0)
    for m in MODELS:
        key = m["name"].split()[0].lower()
        if key in df.index:
            m["measured"] = df.loc[key].to_dict()
            m["tested_by_us"] = True
    return MODELS


def print_table() -> None:
    for m in MODELS:
        print(f"\n== {m['name']} ==")
        for k, v in m.items():
            if k != "name":
                print(f"  {k:16s}: {v}")
    print("\nSelection rule:", SELECTION_RULE)
    hw = get_system_hardware_profile()
    print("Hardware profile:", hw)
    print("Recommendation:", recommend_backend(hw))


if __name__ == "__main__":
    print_table()
