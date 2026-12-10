"""Garment-to-body alignment, control-point correspondence, and temporal stabilization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

try:
    from .garment_loader import LoadedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from garment_loader import LoadedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


CONTROL_POINT_NAMES: tuple[str, ...] = (
    "collar_center",
    "left_shoulder",
    "right_shoulder",
    "chest_center",
    "left_waist",
    "right_waist",
    "waist_center",
    "left_hem",
    "right_hem",
    "hem_center",
)


@dataclass
class GarmentAlignment:
    """Computed geometric correspondence between a garment asset and a person's torso."""

    valid: bool
    status: str  # "OK", "ESTIMATED_HIPS", "ESTIMATED_FROM_MASK", "INSUFFICIENT_LANDMARKS"
    center_px: tuple[float, float] = (0.0, 0.0)
    target_width_px: float = 0.0
    target_height_px: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation_deg: float = 0.0
    source_points: np.ndarray | None = None  # (N, 2) float32 garment pixel coordinates
    target_points: np.ndarray | None = None  # (N, 2) float32 frame pixel coordinates
    source_quad: np.ndarray | None = None  # (4, 2) float32 TL, TR, BR, BL on garment
    target_quad: np.ndarray | None = None  # (4, 2) float32 TL, TR, BR, BL on frame
    affine_matrix: np.ndarray | None = None  # (2, 3) float32
    smoothed: bool = False


def extract_pixel_keypoints(
    landmarks: dict[str, Any] | None,
    frame_width: int,
    frame_height: int,
    normalized: bool = False,
) -> dict[str, tuple[float, float]]:
    """
    Normalize heterogeneous landmark formats into `{name: (x_px, y_px)}`.

    Supports:
    - `01_Computer_Vision` `LandmarkPoint` objects (`.pixel_x`, `.pixel_y`, `.x`, `.y`, `.visible`)
    - `01_Computer_Vision` serialized `LandmarkPoint.to_dict()` payloads
    - `02_Image_Processing` `keypoints_resized` `(x, y)` tuples
    """
    if not landmarks:
        return {}

    def _store_finite(key: str, x_val: float, y_val: float) -> None:
        if math.isfinite(x_val) and math.isfinite(y_val):
            out[key] = (x_val, y_val)

    out: dict[str, tuple[float, float]] = {}
    for name, pt in landmarks.items():
        if pt is None:
            continue

        # 1. LandmarkPoint / RawLandmark dataclass from 01_Computer_Vision
        if hasattr(pt, "pixel_x") and hasattr(pt, "pixel_y"):
            if hasattr(pt, "visible") and not bool(getattr(pt, "visible")):
                continue
            if normalized and hasattr(pt, "x") and hasattr(pt, "y"):
                _store_finite(name, float(pt.x) * frame_width, float(pt.y) * frame_height)
            else:
                _store_finite(name, float(pt.pixel_x), float(pt.pixel_y))
            continue

        if hasattr(pt, "x") and hasattr(pt, "y"):
            x_val, y_val = float(pt.x), float(pt.y)
            if normalized or (0.0 <= x_val <= 1.0 and 0.0 <= y_val <= 1.0 and frame_width > 2):
                _store_finite(name, x_val * frame_width, y_val * frame_height)
            else:
                _store_finite(name, x_val, y_val)
            continue

        # 2. Dict payload
        if isinstance(pt, dict):
            if "visible" in pt and not bool(pt["visible"]):
                continue
            if not normalized and isinstance(pt.get("pixel"), dict):
                px = pt["pixel"]
                _store_finite(name, float(px["x"]), float(px["y"]))
                continue
            if isinstance(pt.get("normalized"), dict):
                nm = pt["normalized"]
                _store_finite(name, float(nm["x"]) * frame_width, float(nm["y"]) * frame_height)
                continue
            if "x" in pt and "y" in pt:
                x_val, y_val = float(pt["x"]), float(pt["y"])
                _store_finite(
                    name,
                    x_val * frame_width if normalized else x_val,
                    y_val * frame_height if normalized else y_val,
                )
            continue

        # 3. Sequence (x, y) or (x, y, z)
        try:
            x_val, y_val = float(pt[0]), float(pt[1])
        except (TypeError, IndexError, KeyError):
            continue
        _store_finite(
            name,
            x_val * frame_width if normalized else x_val,
            y_val * frame_height if normalized else y_val,
        )

    return out


def _estimate_keypoints_from_mask(person_mask: np.ndarray | None) -> dict[str, tuple[float, float]]:
    """Fallback shoulder/hip estimator from a binary person mask when pose landmarks are missing."""
    if person_mask is None:
        return {}
    ys, xs = np.where(person_mask >= 128)
    if len(xs) < 64 or len(ys) < 64:
        return {}

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)
    cx = 0.5 * (x_min + x_max)

    aspect = h / w
    shoulder_y = y_min + (0.20 * h if aspect > 1.5 else 0.25 * h)
    hip_y = y_min + (0.55 * h if aspect > 1.8 else 0.80 * h)

    sh_row = int(np.clip(round(shoulder_y), 0, person_mask.shape[0] - 1))
    row_xs = np.where(person_mask[sh_row] >= 128)[0]
    if len(row_xs) > 10:
        half_sw = max(16.0, 0.34 * float(row_xs.max() - row_xs.min()))
        cx = 0.5 * float(row_xs.min() + row_xs.max())
    else:
        half_sw = 0.24 * w

    return {
        "left_shoulder": (cx + half_sw, shoulder_y),
        "right_shoulder": (cx - half_sw, shoulder_y),
        "left_hip": (cx + 0.82 * half_sw, hip_y),
        "right_hip": (cx - 0.82 * half_sw, hip_y),
    }


def _measure_silhouette_half_widths(
    person_mask: np.ndarray | None,
    sh_mid: np.ndarray,
    u_down: np.ndarray,
    shoulder_width: float,
    torso_h: float,
) -> tuple[float | None, float | None]:
    """
    Measure actual outer shoulder and waist half-widths from `person_mask` around the torso spine.

    Returns `(shoulder_half_px, waist_half_px)` or `(None, None)` when silhouette cues are unreliable.
    """
    if person_mask is None or person_mask.ndim != 2:
        return None, None
    h, w = person_mask.shape[:2]

    def _span_at(pt: np.ndarray) -> float | None:
        cy = int(round(float(pt[1])))
        cx = int(round(float(pt[0])))
        if not (4 <= cy < h - 4 and 4 <= cx < w - 4):
            return None
        row = person_mask[max(0, cy - 2) : min(h, cy + 3), :] >= 128
        occ = np.any(row, axis=0)
        xs = np.where(occ)[0]
        if len(xs) < 8:
            return None
        # Keep the contiguous silhouette segment containing the spine center cx
        splits = np.where(np.diff(xs) > 3)[0] + 1
        for run in np.split(xs, splits):
            if run[0] <= cx <= run[-1]:
                return 0.5 * float(run[-1] - run[0])
        return None

    sh_sil = _span_at(sh_mid + u_down * (0.14 * torso_h))
    waist_sil = _span_at(sh_mid + u_down * (0.58 * torso_h))

    # Reject corrupted or wildly wide background blobs via anatomical ratios
    if sh_sil is not None and not (0.52 * shoulder_width <= sh_sil <= 0.95 * shoulder_width):
        sh_sil = None
    if waist_sil is not None and not (0.40 * shoulder_width <= waist_sil <= 0.92 * shoulder_width):
        waist_sil = None
    return sh_sil, waist_sil


def _ordered_pair(
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(image_left_point, image_right_point)` sorted by X to prevent mirror inversion."""
    a = np.array(p1, dtype=np.float32)
    b = np.array(p2, dtype=np.float32)
    return (a, b) if a[0] <= b[0] else (b, a)


def compute_garment_alignment(
    garment: LoadedGarment,
    landmarks: dict[str, Any] | None,
    frame_shape: tuple[int, int] | tuple[int, int, int],
    person_mask: np.ndarray | None = None,
    clothing_type: str | None = None,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
    landmarks_normalized: bool = False,
) -> GarmentAlignment:
    """
    Compute anatomical control-point correspondences, 4-corner quad, and affine transform
    to align `garment` onto the person's body in `frame_shape`.
    """
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    active_type = clothing_type or garment.clothing_type or "Tops"

    kp = extract_pixel_keypoints(
        landmarks,
        frame_width=frame_w,
        frame_height=frame_h,
        normalized=landmarks_normalized,
    )

    status = "OK"
    if "left_shoulder" not in kp or "right_shoulder" not in kp:
        mask_kp = _estimate_keypoints_from_mask(person_mask)
        if "left_shoulder" in mask_kp and "right_shoulder" in mask_kp:
            kp = {**mask_kp, **kp}
            status = "ESTIMATED_FROM_MASK"
        else:
            return GarmentAlignment(valid=False, status="INSUFFICIENT_LANDMARKS")

    sh_l, sh_r = _ordered_pair(kp["left_shoulder"], kp["right_shoulder"])
    sh_vec = sh_r - sh_l
    shoulder_width = float(np.linalg.norm(sh_vec))
    if shoulder_width < config.min_shoulder_width_px:
        return GarmentAlignment(valid=False, status="INSUFFICIENT_LANDMARKS")

    # Rightward unit axis along shoulders & downward perpendicular torso axis
    u_right = sh_vec / shoulder_width
    u_down = np.array([-u_right[1], u_right[0]], dtype=np.float32)
    if u_down[1] < 0.0:
        u_down = -u_down

    rotation_deg = float(math.degrees(math.atan2(float(sh_vec[1]), float(sh_vec[0]))))
    if abs(rotation_deg) > config.max_rotation_deg:
        clamped_rad = math.radians(math.copysign(config.max_rotation_deg, rotation_deg))
        u_right = np.array([math.cos(clamped_rad), math.sin(clamped_rad)], dtype=np.float32)
        u_down = np.array([-u_right[1], u_right[0]], dtype=np.float32)
        rotation_deg = math.degrees(clamped_rad)

    sh_mid = 0.5 * (sh_l + sh_r)

    # Resolve hips (or synthesize anatomically when close-up laptop webcam crops out hips)
    has_hips = "left_hip" in kp and "right_hip" in kp
    if has_hips:
        hip_l, hip_r = _ordered_pair(kp["left_hip"], kp["right_hip"])
        # Reject clamped bottom-edge hips (seated laptop webcam) so torso never squashes flat
        near_bottom_edge = (hip_l[1] >= 0.96 * frame_h) or (hip_r[1] >= 0.96 * frame_h)
        hip_mid = 0.5 * (hip_l + hip_r)
        torso_h = float(np.dot(hip_mid - sh_mid, u_down))
        if near_bottom_edge or torso_h < 0.85 * shoulder_width or torso_h > 3.2 * shoulder_width:
            has_hips = False

    if not has_hips:
        torso_h = 1.42 * shoulder_width
        hip_mid = sh_mid + u_down * torso_h
        hip_l = hip_mid - u_right * (0.44 * shoulder_width)
        hip_r = hip_mid + u_right * (0.44 * shoulder_width)
        if status == "OK":
            status = "ESTIMATED_HIPS"

    hip_width = max(0.65 * shoulder_width, float(np.linalg.norm(hip_r - hip_l)))

    # Apply garment category scaling (Tops / Outerwear / Dresses / Bottoms)
    width_scale, height_scale = config.get_scale_factors(active_type)
    vert_shift = config.vertical_offset_ratio * torso_h * u_down
    is_bottom = "bottom" in active_type.lower() or "pant" in active_type.lower() or "jean" in active_type.lower()

    if is_bottom:
        # Align top of garment to hips and extend downward
        top_center = hip_mid - u_down * (0.12 * torso_h) + vert_shift
        target_height = max(torso_h * height_scale, 1.35 * hip_width)
        target_width = hip_width * width_scale
        sh_half_w = 0.48 * target_width
        waist_half_w = 0.50 * target_width
        hem_half_w = 0.46 * target_width
        collar_pt = top_center
        t_sh_l = top_center - u_right * sh_half_w
        t_sh_r = top_center + u_right * sh_half_w
        t_chest = top_center + u_down * (0.30 * target_height)
        t_waist_c = top_center + u_down * (0.60 * target_height)
        t_waist_l = t_waist_c - u_right * waist_half_w
        t_waist_r = t_waist_c + u_right * waist_half_w
        t_hem_c = top_center + u_down * target_height
        t_hem_l = t_hem_c - u_right * hem_half_w
        t_hem_r = t_hem_c + u_right * hem_half_w
    else:
        # Upper-body / outerwear / dress alignment anchored cleanly on shoulders and hips
        # Refine torso width subtly using actual outer body silhouette when available
        sil_sh_half, sil_waist_half = _measure_silhouette_half_widths(
            person_mask, sh_mid, u_down, shoulder_width, torso_h
        )
        # Collar sits at the base of the neck (just above shoulder line), strictly above shoulders
        collar_pt = sh_mid - u_down * (config.collar_above_shoulder_ratio * shoulder_width) + vert_shift
        # Garment shoulders sit right on top of the shoulder joints (cleanly below collar_pt, monotonic Y)
        pose_sh_half = 0.5 * shoulder_width * (width_scale * 0.86)
        if sil_sh_half is not None:
            garment_sh_half = float(
                np.clip(
                    0.58 * pose_sh_half + 0.42 * (sil_sh_half * config.fit_scale_multiplier * 0.96),
                    0.78 * pose_sh_half,
                    1.22 * pose_sh_half,
                )
            )
        else:
            garment_sh_half = pose_sh_half

        sh_y_offset = max(0.0, min(0.05, config.collar_above_shoulder_ratio - 0.14))
        t_sh_l = sh_mid - u_right * garment_sh_half - u_down * (sh_y_offset * shoulder_width) + vert_shift
        t_sh_r = sh_mid + u_right * garment_sh_half - u_down * (sh_y_offset * shoulder_width) + vert_shift

        # Subtle torso taper between shoulders and hips (silhouette-informed when clean)
        body_mid_span = 0.5 * (shoulder_width + hip_width)
        pose_waist_half = 0.5 * body_mid_span * (width_scale * 0.78)
        if sil_waist_half is not None:
            waist_half = float(
                np.clip(
                    0.60 * pose_waist_half + 0.40 * (sil_waist_half * config.fit_scale_multiplier * 0.96),
                    0.78 * pose_waist_half,
                    1.20 * pose_waist_half,
                )
            )
        else:
            waist_half = pose_waist_half
        hem_half = max(0.5 * hip_width * (width_scale * 0.90), waist_half * 1.04)

        garment_total_h = torso_h * height_scale
        hem_drop = max(
            torso_h + config.hem_below_hip_ratio * shoulder_width,
            garment_total_h,
        )

        # Follow actual torso spine direction (handles slight leaning naturally)
        spine_vec = hip_mid - sh_mid
        spine_len = max(1.0, float(np.linalg.norm(spine_vec)))
        spine_dir = spine_vec / spine_len

        t_chest = sh_mid + spine_dir * (0.32 * hem_drop) + vert_shift
        t_waist_c = sh_mid + spine_dir * (0.62 * hem_drop) + vert_shift
        t_waist_l = t_waist_c - u_right * waist_half
        t_waist_r = t_waist_c + u_right * waist_half

        t_hem_c = sh_mid + spine_dir * hem_drop + vert_shift
        t_hem_l = t_hem_c - u_right * hem_half
        t_hem_r = t_hem_c + u_right * hem_half

        target_width = float(shoulder_width * width_scale)
        target_height = float(hem_drop + config.collar_above_shoulder_ratio * shoulder_width)

    target_map: dict[str, np.ndarray] = {
        "collar_center": collar_pt,
        "left_shoulder": t_sh_l,
        "right_shoulder": t_sh_r,
        "chest_center": t_chest,
        "left_waist": t_waist_l,
        "right_waist": t_waist_r,
        "waist_center": t_waist_c,
        "left_hem": t_hem_l,
        "right_hem": t_hem_r,
        "hem_center": t_hem_c,
    }

    src_pts_list: list[tuple[float, float]] = []
    dst_pts_list: list[np.ndarray] = []
    for name in CONTROL_POINT_NAMES:
        if name in garment.anchors and name in target_map:
            src_pts_list.append(garment.anchors[name])
            dst_pts_list.append(target_map[name])

    source_points = np.array(src_pts_list, dtype=np.float32)
    target_points = np.array(dst_pts_list, dtype=np.float32)

    # Compute 4-corner bounding quad on source garment -> target torso for perspective/affine modes
    gw, gh = float(garment.width), float(garment.height)
    source_quad = np.array(
        [[0.0, 0.0], [gw - 1.0, 0.0], [gw - 1.0, gh - 1.0], [0.0, gh - 1.0]],
        dtype=np.float32,
    )

    # Fit an optimal similarity/affine transform from the garment anchors to target anchors
    affine_mat, _ = cv2.estimateAffinePartial2D(source_points, target_points, method=cv2.LMEDS)
    if affine_mat is None or not np.isfinite(affine_mat).all():
        try:
            affine_mat = cv2.getAffineTransform(
                np.array(
                    [
                        garment.anchors["left_shoulder"],
                        garment.anchors["right_shoulder"],
                        garment.anchors["hem_center"],
                    ],
                    dtype=np.float32,
                ),
                np.array([t_sh_l, t_sh_r, t_hem_c], dtype=np.float32),
            )
        except cv2.error:
            affine_mat = None

    center = 0.5 * (collar_pt + t_hem_c)
    scale_x = target_width / max(1.0, gw)
    scale_y = target_height / max(1.0, gh)

    if affine_mat is None or not np.isfinite(affine_mat).all():
        tx = float(center[0]) - 0.5 * gw * scale_x
        ty = float(center[1]) - 0.5 * gh * scale_y
        affine_mat = np.array([[scale_x, 0.0, tx], [0.0, scale_y, ty]], dtype=np.float32)
    else:
        affine_mat = affine_mat.astype(np.float32)

    # Project garment corners through a torso trapezoid quad anchored directly to collar & hem
    # (avoids double-applying vertical_offset_ratio and keeps quad aligned when user leans)
    top_half = 0.5 * target_width
    bot_half = 0.5 * max(target_width * 0.88, float(np.linalg.norm(t_hem_r - t_hem_l)) * 1.18)

    top_c = collar_pt - u_down * (0.04 * target_height)
    bot_c = t_hem_c + u_down * (0.04 * target_height)
    target_quad = np.array(
        [
            top_c - u_right * top_half,
            top_c + u_right * top_half,
            bot_c + u_right * bot_half,
            bot_c - u_right * bot_half,
        ],
        dtype=np.float32,
    )

    return GarmentAlignment(
        valid=True,
        status=status,
        center_px=(float(center[0]), float(center[1])),
        target_width_px=float(target_width),
        target_height_px=float(target_height),
        scale_x=float(scale_x),
        scale_y=float(scale_y),
        rotation_deg=float(rotation_deg),
        source_points=source_points,
        target_points=target_points,
        source_quad=source_quad,
        target_quad=target_quad,
        affine_matrix=affine_mat,
        smoothed=False,
    )


class GarmentAligner:
    """Stateful aligner with Exponential Moving Average stabilization across live video frames."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config.validate()
        self._prev_target_points: np.ndarray | None = None
        self._prev_target_quad: np.ndarray | None = None
        self._prev_garment_key: str | None = None

    def reset(self) -> None:
        self._prev_target_points = None
        self._prev_target_quad = None
        self._prev_garment_key = None

    def align(
        self,
        garment: LoadedGarment,
        landmarks: dict[str, Any] | None,
        frame_shape: tuple[int, int] | tuple[int, int, int],
        person_mask: np.ndarray | None = None,
        clothing_type: str | None = None,
        landmarks_normalized: bool = False,
        apply_smoothing: bool | None = None,
        config: TryOnConfig | None = None,
    ) -> GarmentAlignment:
        """Align garment and optionally smooth target control points temporally."""
        active_cfg = config if config is not None else self.config
        alignment = compute_garment_alignment(
            garment=garment,
            landmarks=landmarks,
            frame_shape=frame_shape,
            person_mask=person_mask,
            clothing_type=clothing_type,
            config=active_cfg,
            landmarks_normalized=landmarks_normalized,
        )
        if not alignment.valid:
            self.reset()
            return alignment

        use_smooth = (
            active_cfg.enable_temporal_smoothing
            if apply_smoothing is None
            else bool(apply_smoothing)
        )
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        garment_id = garment.source_path if garment.source_path is not None else f"mem:{id(garment)}"
        garment_key = f"{garment_id}:{garment.width}x{garment.height}:{clothing_type}:{frame_h}x{frame_w}"
        if garment_key != self._prev_garment_key:
            self.reset()
            self._prev_garment_key = garment_key

        alpha = float(active_cfg.alignment_smoothing_alpha)
        if (
            use_smooth
            and alpha < 1.0
            and self._prev_target_points is not None
            and alignment.target_points is not None
            and self._prev_target_points.shape == alignment.target_points.shape
            and self._prev_target_quad is not None
            and alignment.target_quad is not None
        ):
            smoothed_pts = alpha * alignment.target_points + (1.0 - alpha) * self._prev_target_points
            smoothed_quad = alpha * alignment.target_quad + (1.0 - alpha) * self._prev_target_quad
            alignment.target_points = smoothed_pts.astype(np.float32)
            alignment.target_quad = smoothed_quad.astype(np.float32)
            alignment.smoothed = True

            # Refresh affine transform & center from smoothed control points
            if alignment.source_points is not None:
                mat, _ = cv2.estimateAffinePartial2D(
                    alignment.source_points, alignment.target_points, method=cv2.LMEDS
                )
                if mat is not None:
                    alignment.affine_matrix = mat.astype(np.float32)
            center = np.mean(alignment.target_quad, axis=0)
            alignment.center_px = (float(center[0]), float(center[1]))

        self._prev_target_points = (
            alignment.target_points.copy() if alignment.target_points is not None else None
        )
        self._prev_target_quad = (
            alignment.target_quad.copy() if alignment.target_quad is not None else None
        )
        return alignment
