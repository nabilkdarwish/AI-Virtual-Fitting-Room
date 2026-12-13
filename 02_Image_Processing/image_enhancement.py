"""Morphological mask refinement (opening, closing, dilation, erosion) and edge feathering."""

from __future__ import annotations

import cv2
import numpy as np

try:
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
except ImportError:
    from image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig


def _ensure_uint8_mask(mask: np.ndarray) -> np.ndarray:
    """Normalize a 2D mask to binary/grayscale uint8 in [0, 255]."""
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}.")
    if mask.dtype != np.uint8:
        if float(np.max(mask)) <= 1.0:
            return (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
        return np.clip(mask, 0, 255).astype(np.uint8)
    return mask


def _elliptical_kernel(size: int) -> np.ndarray:
    k = max(1, int(size) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def refine_mask_morphology(
    mask: np.ndarray,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    open_kernel_size: int | None = None,
    close_kernel_size: int | None = None,
) -> np.ndarray:
    """Remove isolated noise specks via morphological opening and fill holes via closing."""
    binary = (_ensure_uint8_mask(mask) >= 128).astype(np.uint8) * 255
    open_k = _elliptical_kernel(
        open_kernel_size if open_kernel_size is not None else config.morph_open_kernel_size
    )
    close_k = _elliptical_kernel(
        close_kernel_size if close_kernel_size is not None else config.morph_close_kernel_size
    )

    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_k)
    return cleaned


def dilate_mask(
    mask: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """Expand foreground mask boundaries using elliptical dilation."""
    binary = _ensure_uint8_mask(mask)
    if iterations <= 0:
        return binary.copy()
    return cv2.dilate(binary, _elliptical_kernel(kernel_size), iterations=iterations)


def erode_mask(
    mask: np.ndarray,
    kernel_size: int = 5,
    iterations: int = 1,
) -> np.ndarray:
    """Shrink foreground mask boundaries using elliptical erosion."""
    binary = _ensure_uint8_mask(mask)
    if iterations <= 0:
        return binary.copy()
    return cv2.erode(binary, _elliptical_kernel(kernel_size), iterations=iterations)


def feather_mask_edges(
    mask: np.ndarray,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    kernel_size: int | None = None,
    sigma: float | None = None,
) -> np.ndarray:
    """Smooth mask edges with Gaussian blurring and return a float32 alpha mask in [0.0, 1.0]."""
    u8_mask = _ensure_uint8_mask(mask)
    k = (
        kernel_size
        if kernel_size is not None
        else config.feather_blur_kernel_size
    ) | 1
    active_sigma = sigma if sigma is not None else config.feather_sigma

    alpha = u8_mask.astype(np.float32) / 255.0
    if k <= 1:
        return np.clip(alpha, 0.0, 1.0)
    feathered = cv2.GaussianBlur(alpha, (k, k), sigmaX=active_sigma)
    return np.clip(feathered, 0.0, 1.0).astype(np.float32)


def refine_and_feather_mask(
    mask: np.ndarray,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean mask noise/holes via morphology and smooth boundaries via edge feathering."""
    refined = refine_mask_morphology(mask, config=config)
    feathered_alpha = feather_mask_edges(refined, config=config)
    return refined, feathered_alpha
