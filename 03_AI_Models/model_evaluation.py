"""
model_evaluation.py - Academic quality and performance metrics for 03_AI_Models.

Computes:
  - PSNR (Peak Signal-to-Noise Ratio)
  - SSIM (Structural Similarity Index)
  - LPIPS (Learned Perceptual Image Patch Similarity, when `lpips` + `torch` are installed)
  - FID (Frechet Inception Distance, when `torch` + `torchvision` + `scipy` are installed)
  - Latency (seconds) and Peak GPU VRAM (MB)

Saves per-sample CSV and `evaluation/summary.csv` compatible with `model_research.load_measured()`.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _to_rgb_float(img: Any, size: tuple[int, int] | None = None) -> np.ndarray:
    if isinstance(img, (str, os.PathLike)):
        with Image.open(img) as opened:
            pil = opened.convert("RGB")
    elif isinstance(img, Image.Image):
        pil = img.convert("RGB")
    elif isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
            arr = np.round(np.clip(arr, 0.0, 1.0) * 255.0)
        pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(img).__name__}")

    if size is not None and pil.size != size:
        res_lanczos = getattr(Image, "Resampling", Image).LANCZOS
        pil = pil.resize(size, resample=res_lanczos)
    return np.asarray(pil, dtype=np.float64)


def compute_psnr(generated: Any, target: Any, data_range: float = 255.0) -> float:
    """Compute PSNR (dB) between two RGB images. Returns `inf` for identical images."""
    a = _to_rgb_float(generated)
    b = _to_rgb_float(target, size=(a.shape[1], a.shape[0]))
    try:
        from skimage.metrics import peak_signal_noise_ratio

        return float(peak_signal_noise_ratio(b, a, data_range=data_range))
    except ImportError:
        mse = float(np.mean((a - b) ** 2))
        if mse == 0.0:
            return float("inf")
        return float(10.0 * np.log10((data_range**2) / mse))


def compute_ssim(generated: Any, target: Any, data_range: float = 255.0) -> float:
    """Compute mean SSIM across RGB channels in [0, 1] (or [-1, 1] edge cases)."""
    a = _to_rgb_float(generated)
    b = _to_rgb_float(target, size=(a.shape[1], a.shape[0]))
    try:
        from skimage.metrics import structural_similarity

        return float(structural_similarity(b, a, channel_axis=2, data_range=data_range))
    except ImportError:
        from scipy.ndimage import gaussian_filter

        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        sigma = 1.5
        ssim_channels = []
        for ch in range(3):
            x = a[:, :, ch]
            y = b[:, :, ch]
            mu_x = gaussian_filter(x, sigma=sigma)
            mu_y = gaussian_filter(y, sigma=sigma)
            mu_x2 = mu_x * mu_x
            mu_y2 = mu_y * mu_y
            mu_xy = mu_x * mu_y
            sigma_x2 = gaussian_filter(x * x, sigma=sigma) - mu_x2
            sigma_y2 = gaussian_filter(y * y, sigma=sigma) - mu_y2
            sigma_xy = gaussian_filter(x * y, sigma=sigma) - mu_xy
            num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
            den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
            ssim_map = num / np.maximum(den, 1e-12)
            ssim_channels.append(float(np.mean(ssim_map)))
        return float(np.mean(ssim_channels))


_LPIPS_MODELS: dict[str, Any] = {}


def compute_lpips(generated: Any, target: Any, net: str = "alex") -> float | None:
    """
    Compute LPIPS perceptual distance (lower is better).

    Returns `None` if `lpips` or `torch` is not installed in the current environment.
    """
    try:
        import lpips
        import torch
    except ImportError:
        return None

    a = _to_rgb_float(generated)
    b = _to_rgb_float(target, size=(a.shape[1], a.shape[0]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = f"{net}:{device}"
    if key not in _LPIPS_MODELS:
        _LPIPS_MODELS[key] = lpips.LPIPS(net=net).to(device).eval()
    model = _LPIPS_MODELS[key]

    ta = (
        torch.from_numpy((a / 127.5 - 1.0).transpose(2, 0, 1))
        .unsqueeze(0)
        .float()
        .to(device)
    )
    tb = (
        torch.from_numpy((b / 127.5 - 1.0).transpose(2, 0, 1))
        .unsqueeze(0)
        .float()
        .to(device)
    )
    with torch.inference_mode():
        val = model(ta, tb)
    return float(val.item())


def compute_fid(
    real_images: Sequence[Any], generated_images: Sequence[Any]
) -> float | None:
    """
    Compute Frechet Inception Distance (FID) between two image sets.

    Requires `torch`, `torchvision`, `scipy`, and at least 2 images per set.
    Returns `None` when dependencies or sample count are insufficient.
    """
    if len(real_images) < 2 or len(generated_images) < 2:
        return None
    try:
        import torch
        from scipy import linalg
        from torchvision import models, transforms
    except ImportError:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = models.Inception_V3_Weights.DEFAULT
    inception = models.inception_v3(weights=weights, transform_input=False)
    inception.fc = torch.nn.Identity()
    inception = inception.to(device).eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def _extract(imgs: Sequence[Any]) -> np.ndarray:
        feats = []
        with torch.inference_mode():
            for item in imgs:
                arr = _to_rgb_float(item).astype(np.uint8)
                pil = Image.fromarray(arr, mode="RGB")
                tensor = preprocess(pil).unsqueeze(0).to(device)
                feat = inception(tensor).cpu().numpy()[0]
                feats.append(feat)
        return np.stack(feats, axis=0)

    f_real = _extract(real_images)
    f_gen = _extract(generated_images)
    mu1, sigma1 = np.mean(f_real, axis=0), np.cov(f_real, rowvar=False)
    mu2, sigma2 = np.mean(f_gen, axis=0), np.cov(f_gen, rowvar=False)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fid)


def evaluate_pair(
    generated: Any,
    target: Any,
    include_lpips: bool = True,
) -> dict[str, float | None]:
    """Compute image-quality metrics `(psnr, ssim, lpips)` for a single generated/target pair."""
    psnr = compute_psnr(generated, target)
    ssim = compute_ssim(generated, target)
    lpips_val = compute_lpips(generated, target) if include_lpips else None
    return {
        "psnr": round(psnr, 4) if np.isfinite(psnr) else float("inf"),
        "ssim": round(ssim, 4),
        "lpips": round(lpips_val, 4) if lpips_val is not None else None,
    }


def evaluate_samples(
    samples: Sequence[dict[str, Any]],
    backend: str = "baseline",
    preset: str | None = None,
    output_dir: str | os.PathLike = "evaluation",
    include_fid: bool = False,
) -> dict[str, Any]:
    """
    Run `virtual_try_on` across a list of sample dicts and write `summary.csv`.

    Each item in `samples` must contain:
      - `person`: person image (PIL / ndarray / path)
      - `garment`: garment image (PIL / ndarray / path)
      - `mask`: clothing mask (PIL / ndarray / path)
      - `target` (optional): ground-truth target image (defaults to `person` for self-reconstruction)
      - `id` (optional): sample identifier
    """
    import pandas as pd
    from model_interface import virtual_try_on

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    gen_imgs: list[Image.Image] = []
    target_imgs: list[Image.Image] = []

    for idx, sample in enumerate(samples):
        sample_id = sample.get("id", f"sample_{idx:03d}")
        target = sample.get("target", sample["person"])
        gen_img, info = virtual_try_on(
            sample["person"],
            sample["garment"],
            sample["mask"],
            backend=backend,
            preset=preset,
            return_info=True,
        )
        metrics = evaluate_pair(gen_img, target)
        gen_imgs.append(gen_img)
        target_imgs.append(
            Image.fromarray(_to_rgb_float(target).astype(np.uint8), mode="RGB")
        )
        rows.append(
            {
                "sample_id": sample_id,
                "backend_requested": info["backend_requested"],
                "backend_used": info["backend_used"],
                "seconds": info["seconds"],
                "peak_gpu_MB": info["peak_gpu_MB"],
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "lpips": metrics["lpips"],
                "fallback_reason": info["fallback_reason"],
            }
        )

    detail_df = pd.DataFrame(rows)
    detail_csv = out_path / f"{backend}_details.csv"
    detail_df.to_csv(detail_csv, index=False)

    finite_psnr = detail_df["psnr"].replace([np.inf, -np.inf], np.nan).dropna()
    lpips_vals = (
        detail_df["lpips"].dropna() if "lpips" in detail_df else pd.Series(dtype=float)
    )
    gpu_vals = (
        detail_df["peak_gpu_MB"].dropna()
        if "peak_gpu_MB" in detail_df
        else pd.Series(dtype=float)
    )
    fid_val = compute_fid(target_imgs, gen_imgs) if include_fid else None

    summary_row = {
        "n_samples": len(rows),
        "backend_used": rows[0]["backend_used"] if rows else backend,
        "mean_seconds": round(float(detail_df["seconds"].mean()), 4) if rows else None,
        "mean_psnr": round(float(finite_psnr.mean()), 4)
        if len(finite_psnr) > 0
        else None,
        "mean_ssim": round(float(detail_df["ssim"].mean()), 4) if rows else None,
        "mean_lpips": round(float(lpips_vals.mean()), 4)
        if len(lpips_vals) > 0
        else None,
        "fid": round(float(fid_val), 4) if fid_val is not None else None,
        "peak_gpu_MB": round(float(gpu_vals.max()), 2) if len(gpu_vals) > 0 else None,
    }

    summary_csv = out_path / "summary.csv"
    row_df = pd.DataFrame([summary_row], index=[backend.lower()])
    if summary_csv.is_file():
        existing_df = pd.read_csv(summary_csv, index_col=0)
        existing_df = existing_df.drop(index=backend.lower(), errors="ignore")
        summary_df = pd.concat([existing_df, row_df])
    else:
        summary_df = row_df
    summary_df.index.name = "model"
    summary_df.to_csv(summary_csv)

    return {"summary": summary_row, "details": rows, "summary_csv": str(summary_csv)}


if __name__ == "__main__":
    # Quick synthetic self-test when invoked directly
    p = np.full((256, 192, 3), 220, dtype=np.uint8)
    p[60:190, 46:146] = (70, 90, 120)
    g = np.full((256, 192, 3), 255, dtype=np.uint8)
    g[40:200, 40:152] = (180, 40, 50)
    m = np.zeros((256, 192), dtype=np.uint8)
    m[60:190, 46:146] = 255

    pair_scores = evaluate_pair(p, p, include_lpips=False)
    print("Self-check (identical):", pair_scores)
    diff_scores = evaluate_pair(g, p, include_lpips=False)
    print("Self-check (different):", diff_scores)
