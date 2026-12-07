"""Geometric garment warping: Thin Plate Spline (TPS), Perspective, and Affine transforms."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

try:
    from .garment_alignment import GarmentAlignment
    from .garment_loader import LoadedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from garment_alignment import GarmentAlignment
    from garment_loader import LoadedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


@dataclass
class WarpedGarment:
    """Garment warped into the target person frame coordinate space."""

    rgb: np.ndarray  # (H, W, 3) uint8 RGB
    alpha: np.ndarray  # (H, W) float32 in [0.0, 1.0]
    rgba: np.ndarray  # (H, W, 4) uint8 RGBA
    mask: np.ndarray  # (H, W) uint8 binary (0 or 255)
    method_used: str  # "tps", "perspective", "affine", "empty"
    latency_ms: float = 0.0


def _empty_warped(frame_h: int, frame_w: int, method: str = "empty") -> WarpedGarment:
    rgb = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
    alpha = np.zeros((frame_h, frame_w), dtype=np.float32)
    rgba = np.zeros((frame_h, frame_w, 4), dtype=np.uint8)
    mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    return WarpedGarment(rgb=rgb, alpha=alpha, rgba=rgba, mask=mask, method_used=method)


def _tps_kernel(dist_sq: np.ndarray) -> np.ndarray:
    """2D Thin Plate Spline radial basis function U(r) = r^2 * log(r^2)."""
    safe = np.maximum(dist_sq, 1e-12)
    out = dist_sq * np.log(safe)
    out[dist_sq <= 1e-12] = 0.0
    return out


def _solve_tps_weights(
    dst_pts: np.ndarray,
    src_pts: np.ndarray,
    regularization: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve inverse Thin Plate Spline mapping `dst_pts -> src_pts` in normalized coordinates.

    Returns `(weights, affine_coeffs, dst_norm, dst_center, dst_scale, src_center_scale)`.
    """
    dst = np.asarray(dst_pts, dtype=np.float64)
    src = np.asarray(src_pts, dtype=np.float64)
    n = dst.shape[0]
    if n < 4:
        raise ValueError(f"TPS requires at least 4 control points, got {n}.")

    dst_center = np.mean(dst, axis=0)
    dst_scale = max(1.0, float(np.max(np.linalg.norm(dst - dst_center, axis=1))))
    dst_norm = (dst - dst_center) / dst_scale

    src_center = np.mean(src, axis=0)
    src_scale = max(1.0, float(np.max(np.linalg.norm(src - src_center, axis=1))))
    src_norm = (src - src_center) / src_scale

    diff = dst_norm[:, None, :] - dst_norm[None, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    K = _tps_kernel(dist_sq) + float(regularization) * np.eye(n, dtype=np.float64)

    P = np.concatenate([np.ones((n, 1), dtype=np.float64), dst_norm], axis=1)
    L = np.zeros((n + 3, n + 3), dtype=np.float64)
    L[:n, :n] = K
    L[:n, n:] = P
    L[n:, :n] = P.T

    rhs = np.zeros((n + 3, 2), dtype=np.float64)
    rhs[:n, :] = src_norm

    try:
        sol = np.linalg.solve(L, rhs)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(L, rhs, rcond=None)

    if not np.isfinite(sol).all() or float(np.max(np.abs(sol))) > 1e4:
        raise ValueError("Ill-conditioned TPS linear system; falling back to perspective warp.")

    weights = sol[:n, :]  # (n, 2)
    affine_coeffs = sol[n:, :]  # (3, 2)
    src_stats = np.array([src_center[0], src_center[1], src_scale], dtype=np.float64)
    return weights, affine_coeffs, dst_norm, dst_center, np.array([dst_scale], dtype=np.float64), src_stats


def _build_target_roi_mask(
    target_quad: np.ndarray | None,
    frame_h: int,
    frame_w: int,
    margin: float = 0.35,
) -> np.ndarray | None:
    """Create a generous polygonal mask around the aligned torso quad to clip TPS far-field artifacts."""
    if target_quad is None or target_quad.shape != (4, 2):
        return None
    center = np.mean(target_quad, axis=0)
    expanded = center + (target_quad - center) * (1.0 + margin)
    poly = np.round(expanded).astype(np.int32)
    roi = np.zeros((frame_h, frame_w), dtype=np.uint8)
    cv2.fillConvexPoly(roi, poly, 255)
    return roi


def warp_garment_affine(
    garment: LoadedGarment,
    alignment: GarmentAlignment,
    output_shape: tuple[int, int] | tuple[int, int, int],
) -> WarpedGarment:
    """Fast rigid/similarity affine garment warp baseline."""
    t0 = time.perf_counter()
    frame_h, frame_w = int(output_shape[0]), int(output_shape[1])
    if not alignment.valid or alignment.affine_matrix is None:
        return _empty_warped(frame_h, frame_w)

    mat = alignment.affine_matrix.astype(np.float32)
    if not np.isfinite(mat).all():
        return _empty_warped(frame_h, frame_w)

    warped_rgb = cv2.warpAffine(
        garment.rgb,
        mat,
        (frame_w, frame_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_alpha = cv2.warpAffine(
        garment.alpha.astype(np.float32),
        mat,
        (frame_w, frame_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_alpha = np.clip(warped_alpha, 0.0, 1.0).astype(np.float32)
    warped_rgb = np.where(warped_alpha[:, :, None] > 1e-4, warped_rgb, 0).astype(np.uint8)
    mask = (warped_alpha >= 0.5).astype(np.uint8) * 255
    rgba = np.dstack([warped_rgb, np.clip(warped_alpha * 255.0, 0, 255).astype(np.uint8)])
    return WarpedGarment(
        rgb=warped_rgb,
        alpha=warped_alpha,
        rgba=rgba,
        mask=mask,
        method_used="affine",
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def warp_garment_perspective(
    garment: LoadedGarment,
    alignment: GarmentAlignment,
    output_shape: tuple[int, int] | tuple[int, int, int],
) -> WarpedGarment:
    """4-corner homography / perspective warp matching shoulder-to-hip taper."""
    t0 = time.perf_counter()
    frame_h, frame_w = int(output_shape[0]), int(output_shape[1])
    if (
        not alignment.valid
        or alignment.source_quad is None
        or alignment.target_quad is None
    ):
        return _empty_warped(frame_h, frame_w)

    dst_quad = alignment.target_quad.astype(np.float32)
    quad_area = float(cv2.contourArea(dst_quad))
    if not np.isfinite(dst_quad).all() or quad_area < 16.0:
        return warp_garment_affine(garment, alignment, output_shape)

    try:
        H = cv2.getPerspectiveTransform(
            alignment.source_quad.astype(np.float32),
            dst_quad,
        )
    except cv2.error:
        return warp_garment_affine(garment, alignment, output_shape)

    if not np.isfinite(H).all():
        return warp_garment_affine(garment, alignment, output_shape)

    warped_rgb = cv2.warpPerspective(
        garment.rgb,
        H,
        (frame_w, frame_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_alpha = cv2.warpPerspective(
        garment.alpha.astype(np.float32),
        H,
        (frame_w, frame_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_alpha = np.clip(warped_alpha, 0.0, 1.0).astype(np.float32)
    warped_rgb = np.where(warped_alpha[:, :, None] > 1e-4, warped_rgb, 0).astype(np.uint8)
    mask = (warped_alpha >= 0.5).astype(np.uint8) * 255
    rgba = np.dstack([warped_rgb, np.clip(warped_alpha * 255.0, 0, 255).astype(np.uint8)])
    return WarpedGarment(
        rgb=warped_rgb,
        alpha=warped_alpha,
        rgba=rgba,
        mask=mask,
        method_used="perspective",
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def warp_garment_tps(
    garment: LoadedGarment,
    alignment: GarmentAlignment,
    output_shape: tuple[int, int] | tuple[int, int, int],
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> WarpedGarment:
    """
    Non-rigid Thin Plate Spline (TPS) garment warp evaluated on a coarse grid
    and upsampled for fast, hole-free sub-pixel `cv2.remap`.
    """
    t0 = time.perf_counter()
    frame_h, frame_w = int(output_shape[0]), int(output_shape[1])
    if (
        not alignment.valid
        or alignment.source_points is None
        or alignment.target_points is None
        or len(alignment.source_points) < 4
    ):
        return warp_garment_perspective(garment, alignment, output_shape)

    try:
        weights, affine_coeffs, dst_norm, dst_center, dst_scale_arr, src_stats = (
            _solve_tps_weights(
                dst_pts=alignment.target_points,
                src_pts=alignment.source_points,
                regularization=config.tps_regularization,
            )
        )
    except (ValueError, np.linalg.LinAlgError):
        return warp_garment_perspective(garment, alignment, output_shape)

    dst_scale = float(dst_scale_arr[0])
    src_cx, src_cy, src_scale = float(src_stats[0]), float(src_stats[1]), float(src_stats[2])

    grid_w = min(frame_w, max(16, int(config.tps_grid_size)))
    grid_h = min(frame_h, max(16, int(round(grid_w * (frame_h / max(1, frame_w))))))

    xs = np.linspace(0.0, float(frame_w - 1), grid_w, dtype=np.float64)
    ys = np.linspace(0.0, float(frame_h - 1), grid_h, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    grid_norm = (grid_pts - dst_center) / dst_scale  # (G, 2)

    diff = grid_norm[:, None, :] - dst_norm[None, :, :]  # (G, N, 2)
    dist_sq = np.sum(diff * diff, axis=2)  # (G, N)
    U = _tps_kernel(dist_sq)

    P_grid = np.concatenate([np.ones((grid_norm.shape[0], 1), dtype=np.float64), grid_norm], axis=1)
    mapped_norm = U @ weights + P_grid @ affine_coeffs  # (G, 2)

    map_x_coarse = (mapped_norm[:, 0] * src_scale + src_cx).reshape(grid_h, grid_w).astype(np.float32)
    map_y_coarse = (mapped_norm[:, 1] * src_scale + src_cy).reshape(grid_h, grid_w).astype(np.float32)

    if (grid_h, grid_w) != (frame_h, frame_w):
        map_x = cv2.resize(map_x_coarse, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
        map_y = cv2.resize(map_y_coarse, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
    else:
        map_x, map_y = map_x_coarse, map_y_coarse

    warped_rgb = cv2.remap(
        garment.rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_alpha = cv2.remap(
        garment.alpha.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    warped_alpha = np.clip(warped_alpha, 0.0, 1.0).astype(np.float32)

    # Guard against far-field TPS extrapolation outside the expanded torso region
    roi_mask = _build_target_roi_mask(alignment.target_quad, frame_h, frame_w, margin=0.35)
    if roi_mask is not None:
        warped_alpha = np.where(roi_mask > 0, warped_alpha, 0.0).astype(np.float32)
    warped_rgb = np.where(warped_alpha[:, :, None] > 1e-4, warped_rgb, 0).astype(np.uint8)

    mask = (warped_alpha >= 0.5).astype(np.uint8) * 255
    rgba = np.dstack([warped_rgb, np.clip(warped_alpha * 255.0, 0, 255).astype(np.uint8)])
    return WarpedGarment(
        rgb=warped_rgb,
        alpha=warped_alpha,
        rgba=rgba,
        mask=mask,
        method_used="tps",
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


class GarmentWarper:
    """Unified dispatcher supporting TPS, Perspective, and Affine warping."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config.validate()

    def warp(
        self,
        garment: LoadedGarment,
        alignment: GarmentAlignment,
        output_shape: tuple[int, int] | tuple[int, int, int],
        method: str | None = None,
        config: TryOnConfig | None = None,
    ) -> WarpedGarment:
        active_cfg = config if config is not None else self.config
        active_method = (method or active_cfg.warping_method).lower()
        if not alignment.valid:
            return _empty_warped(int(output_shape[0]), int(output_shape[1]))
        if active_method == "tps":
            return warp_garment_tps(garment, alignment, output_shape, config=active_cfg)
        if active_method == "perspective":
            return warp_garment_perspective(garment, alignment, output_shape)
        if active_method == "affine":
            return warp_garment_affine(garment, alignment, output_shape)
        raise ValueError(f"Unsupported warping method: {active_method}")
