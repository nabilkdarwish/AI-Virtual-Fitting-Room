"""Real-time geometric garment warping (Thin Plate Spline, Perspective, Affine) without edge halos."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

try:
    from .garment_alignment import AlignmentGeometry
    from .garment_loader import LoadedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from garment_alignment import AlignmentGeometry
    from garment_loader import LoadedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


@dataclass
class WarpedGarmentResult:
    """Aligned & warped garment canvas ready for 03_AI_Models or 04_Virtual_TryOn compositing."""

    aligned_garment_rgba: np.ndarray  # uint8 (H, W, 4) RGBA
    aligned_garment_rgb: np.ndarray  # uint8 (H, W, 3) RGB composited on clean background
    aligned_garment_mask: np.ndarray  # uint8 (H, W) binary 0/255
    aligned_garment_alpha: np.ndarray  # float32 (H, W) in [0.0, 1.0]
    warp_mode: str
    latency_ms: float


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """Thin Plate Spline radial basis kernel U(r) = r^2 * log(r^2 + eps)."""
    return r2 * np.log(r2 + 1e-12)


def _solve_tps_weights(
    ctrl_src: np.ndarray,
    ctrl_dst: np.ndarray,
    regularization: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve regularized 2D Thin Plate Spline mapping ctrl_src -> ctrl_dst.

    Returns coefficient matrix of shape (N + 3, 2) for x and y target coordinates.
    Note: For inverse cv2.remap, call with (dst_points, src_points).
    """
    pts = ctrl_src.astype(np.float64)
    vals = ctrl_dst.astype(np.float64)
    n = pts.shape[0]

    # Normalize coordinates for numerical conditioning
    mean = pts.mean(axis=0)
    scale = max(1.0, float(np.std(pts)))
    p_norm = (pts - mean) / scale

    diff = p_norm[:, None, :] - p_norm[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    K = _tps_kernel(r2) + regularization * np.eye(n, dtype=np.float64)

    P = np.concatenate([np.ones((n, 1), dtype=np.float64), p_norm], axis=1)
    A = np.zeros((n + 3, n + 3), dtype=np.float64)
    A[:n, :n] = K
    A[:n, n:] = P
    A[n:, :n] = P.T

    B = np.zeros((n + 3, 2), dtype=np.float64)
    B[:n, :] = vals

    try:
        weights = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        weights, *_ = np.linalg.lstsq(A, B, rcond=None)
    return weights, p_norm, mean, scale


def _evaluate_tps_grid(
    target_h: int,
    target_w: int,
    ctrl_dst: np.ndarray,
    ctrl_src: np.ndarray,
    regularization: float = 1e-3,
    grid_stride: int = 4,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dense inverse remap grids (map_x, map_y) in float32 using coarse TPS + bilinear upsampling."""
    weights, p_norm, mean, scale = _solve_tps_weights(
        ctrl_dst, ctrl_src, regularization=regularization
    )
    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
    else:
        rx0, ry0, rx1, ry1 = 0, 0, target_w, target_h
    rw = max(1, rx1 - rx0)
    rh = max(1, ry1 - ry0)

    stride = max(1, int(grid_stride))
    gh = max(2, int(np.ceil(rh / stride)) + 1)
    gw = max(2, int(np.ceil(rw / stride)) + 1)

    xs = np.linspace(float(rx0), float(rx1 - 1), gw, dtype=np.float64)
    ys = np.linspace(float(ry0), float(ry1 - 1), gh, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    grid_pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    q_norm = (grid_pts - mean) / scale

    # Pairwise squared distances (M, N)
    diff = q_norm[:, None, :] - p_norm[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    U = _tps_kernel(r2)
    Q_aff = np.concatenate([np.ones((q_norm.shape[0], 1), dtype=np.float64), q_norm], axis=1)

    mapped = U @ weights[: len(p_norm)] + Q_aff @ weights[len(p_norm) :]
    map_x_coarse = mapped[:, 0].reshape(gh, gw).astype(np.float32)
    map_y_coarse = mapped[:, 1].reshape(gh, gw).astype(np.float32)

    if stride == 1 and (gh, gw) == (rh, rw):
        return map_x_coarse, map_y_coarse

    map_x = cv2.resize(map_x_coarse, (rw, rh), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(map_y_coarse, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return map_x, map_y


def _premultiply_rgba(rgba: np.ndarray) -> np.ndarray:
    """Premultiply RGB by alpha before spatial warping to eliminate dark border halos."""
    f = rgba.astype(np.float32)
    a = f[:, :, 3:4] / 255.0
    f[:, :, :3] *= a
    return f


def _unpremultiply_rgba(premul: np.ndarray) -> np.ndarray:
    """Recover straight RGBA uint8 after spatial interpolation."""
    a = np.clip(premul[:, :, 3:4], 0.0, 255.0)
    rgb = np.zeros_like(premul[:, :, :3])
    valid = a[:, :, 0] > 1.0
    rgb[valid] = premul[:, :, :3][valid] / (a[valid] / 255.0)
    out = np.concatenate([np.clip(rgb, 0.0, 255.0), a], axis=2)
    return out.astype(np.uint8)


def _select_four_corners(pts: np.ndarray) -> np.ndarray:
    """Select the 4 outer corners (top-left, top-right, bottom-right, bottom-left) from 12-pt mesh."""
    # Mesh layout: 4 rows x 3 cols -> indices: row0=[0,1,2], row3=[9,10,11]
    if len(pts) >= 12:
        return np.array([pts[0], pts[2], pts[11], pts[9]], dtype=np.float32)
    return pts[:4].astype(np.float32)


class GarmentWarper:
    """Warps a LoadedGarment into target body coordinates via TPS, Perspective, or Affine transform."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config

    def warp(
        self,
        garment: LoadedGarment,
        alignment: AlignmentGeometry,
        mode: str | None = None,
    ) -> WarpedGarmentResult:
        """Warp garment RGBA onto the target (H, W) canvas cleanly."""
        t0 = time.perf_counter()
        active_mode = (mode or self.config.default_warp_mode).strip().lower()
        target_h, target_w = alignment.target_height, alignment.target_width

        src_pts = alignment.src_points.astype(np.float32)
        dst_pts = alignment.dst_points.astype(np.float32)

        if active_mode == "tps" and alignment.articulated_parts and garment.parts:
            warped_premul = np.zeros((target_h, target_w, 4), dtype=np.float32)
            ordered_parts = sorted(alignment.articulated_parts, key=lambda p: p.z_order)
            for part_geom in ordered_parts:
                g_part = garment.parts.get(part_geom.name)
                if g_part is None:
                    continue
                p_dst = part_geom.dst_points.astype(np.float32)
                p_src = part_geom.src_points.astype(np.float32)
                # Compute tight ROI around destination limb/torso with generous padding for cuffs & collars
                span_x = float(p_dst[:, 0].max() - p_dst[:, 0].min())
                span_y = float(p_dst[:, 1].max() - p_dst[:, 1].min())
                pad = max(24, int(round(0.38 * max(span_x, span_y))))
                rx0 = max(0, int(np.floor(p_dst[:, 0].min())) - pad)
                ry0 = max(0, int(np.floor(p_dst[:, 1].min())) - pad)
                rx1 = min(target_w, int(np.ceil(p_dst[:, 0].max())) + pad + 1)
                ry1 = min(target_h, int(np.ceil(p_dst[:, 1].max())) + pad + 1)
                if rx1 <= rx0 + 2 or ry1 <= ry0 + 2:
                    continue

                map_x, map_y = _evaluate_tps_grid(
                    target_h=target_h,
                    target_w=target_w,
                    ctrl_dst=p_dst,
                    ctrl_src=p_src,
                    regularization=self.config.tps_regularization,
                    grid_stride=self.config.tps_grid_stride,
                    roi=(rx0, ry0, rx1, ry1),
                )
                part_premul = g_part.premul_rgba
                if part_premul is None:
                    part_premul = _premultiply_rgba(g_part.rgba)
                    g_part.premul_rgba = part_premul
                roi_warped = cv2.remap(
                    part_premul,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0.0, 0.0, 0.0, 0.0),
                )
                # Porter-Duff source-over compositing in premultiplied RGBA (seamless joint blend!)
                dst_slice = warped_premul[ry0:ry1, rx0:rx1]
                fg_a = np.clip(roi_warped[:, :, 3:4] / 255.0, 0.0, 1.0)
                warped_premul[ry0:ry1, rx0:rx1] = roi_warped + dst_slice * (1.0 - fg_a)
        elif active_mode == "tps":
            premul = _premultiply_rgba(garment.rgba)
            map_x, map_y = _evaluate_tps_grid(
                target_h=target_h,
                target_w=target_w,
                ctrl_dst=dst_pts,
                ctrl_src=src_pts,
                regularization=self.config.tps_regularization,
                grid_stride=self.config.tps_grid_stride,
            )
            warped_premul = cv2.remap(
                premul,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0.0, 0.0, 0.0, 0.0),
            )
        elif active_mode == "perspective":
            premul = _premultiply_rgba(garment.rgba)
            src4 = _select_four_corners(src_pts)
            dst4 = _select_four_corners(dst_pts)
            H_mat = cv2.getPerspectiveTransform(src4, dst4)
            warped_premul = cv2.warpPerspective(
                premul,
                H_mat,
                (target_w, target_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0.0, 0.0, 0.0, 0.0),
            )
        elif active_mode == "affine":
            premul = _premultiply_rgba(garment.rgba)
            M_mat, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
            if M_mat is None:
                src3 = _select_four_corners(src_pts)[:3]
                dst3 = _select_four_corners(dst_pts)[:3]
                M_mat = cv2.getAffineTransform(src3, dst3)
            warped_premul = cv2.warpAffine(
                premul,
                M_mat,
                (target_w, target_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0.0, 0.0, 0.0, 0.0),
            )
        else:
            raise ValueError(f"Unsupported warp mode: {active_mode!r}. Expected 'tps', 'perspective', or 'affine'.")

        rgba = _unpremultiply_rgba(warped_premul)
        alpha_f = (rgba[:, :, 3].astype(np.float32) / 255.0)
        binary_mask = (rgba[:, :, 3] >= self.config.alpha_threshold).astype(np.uint8) * 255

        bg = np.array(self.config.aligned_rgb_background, dtype=np.float32)
        rgb = np.clip(
            rgba[:, :, :3].astype(np.float32) * alpha_f[:, :, None] + bg * (1.0 - alpha_f[:, :, None]),
            0.0,
            255.0,
        ).astype(np.uint8)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return WarpedGarmentResult(
            aligned_garment_rgba=rgba,
            aligned_garment_rgb=rgb,
            aligned_garment_mask=binary_mask,
            aligned_garment_alpha=alpha_f.astype(np.float32),
            warp_mode=active_mode,
            latency_ms=latency_ms,
        )
