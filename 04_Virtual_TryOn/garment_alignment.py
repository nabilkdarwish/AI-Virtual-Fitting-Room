"""Body-to-garment geometric alignment supporting full-body and close-up laptop webcam framing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from .garment_loader import LoadedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from garment_loader import LoadedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


def _top_hem_extension_ratio(garment: LoadedGarment) -> float:
    """Return the signed length offset relative to a regular hip-length top, in shoulder widths."""
    metadata = garment.metadata or {}
    explicit = metadata.get("hem_extension_ratio")
    if explicit is not None:
        try:
            value = float(explicit)
            if math.isfinite(value):
                return float(np.clip(value, -0.25, 1.60))
        except (TypeError, ValueError):
            pass

    profile = str(metadata.get("body_length_profile", metadata.get("hem_length", ""))).strip().casefold()
    profile_ratios = {
        "cropped": -0.18,
        "crop": -0.18,
        "short": -0.14,
        "hip": 0.0,
        "regular": 0.0,
        "long": 0.40,
        "longline": 0.40,
        "tunic": 0.45,
        "mid-thigh": 0.55,
        "thigh": 0.55,
        "knee": 0.95,
        "calf": 1.25,
        "maxi": 1.35,
        "ankle": 1.40,
    }
    if profile in profile_ratios:
        return profile_ratios[profile]

    name = str(metadata.get("product_name", "")).strip().casefold()
    if any(kw in name for kw in ("cropped", "crop top", "crop sweater", "crop sweatshirt", "bolero")):
        return -0.18

    article = str(metadata.get("article_type", "")).strip().casefold()
    if article in {"kurta", "kurtas", "kurti", "kurtis", "tunic", "tunics"}:
        return 0.48

    if "longline" in name or any(
        phrase in name
        for phrase in ("long shirt", "long tunic", "long kurta", "long coat", "long cardigan", "galabeya", "thobe")
    ):
        return 0.48

    # Infer subtle cropped vs. longer cut from true isolated 3-part torso aspect when unannotated
    if "torso" in (garment.parts or {}) and metadata.get("torso_aspect_ratio") is not None:
        try:
            asp = float(metadata["torso_aspect_ratio"])
            if math.isfinite(asp):
                if asp < 1.38:
                    return float(np.clip((asp - 1.38) * 0.45, -0.18, 0.0))
                if asp > 1.75:
                    return float(np.clip((asp - 1.75) * 0.35, 0.0, 0.25))
        except (TypeError, ValueError):
            pass
    return 0.0


def _compute_dress_length_px(
    garment: LoadedGarment,
    torso_h: float,
    sw: float,
    sh_center: np.ndarray,
    kp: dict[str, tuple[float, float]],
    cfg: TryOnConfig,
) -> float:
    """Compute target dress / galabeya / robe vertical drop from shoulder center in pixels."""
    knee_dist: float | None = None
    if "left_knee" in kp and "right_knee" in kp:
        knee_y = 0.5 * (float(kp["left_knee"][1]) + float(kp["right_knee"][1]))
        if knee_y - float(sh_center[1]) > torso_h * 1.15:
            knee_dist = knee_y - float(sh_center[1])

    ankle_dist: float | None = None
    if "left_ankle" in kp and "right_ankle" in kp:
        ankle_y = 0.5 * (float(kp["left_ankle"][1]) + float(kp["right_ankle"][1]))
        if ankle_y - float(sh_center[1]) > torso_h * 1.45:
            ankle_dist = ankle_y - float(sh_center[1])

    metadata = garment.metadata or {}
    profile = str(metadata.get("body_length_profile", "")).strip().casefold()
    ext = _top_hem_extension_ratio(garment)
    if profile in {"calf", "ankle", "maxi"} or ext >= 1.10:
        if knee_dist is not None and ankle_dist is not None and ankle_dist > knee_dist:
            return knee_dist + 0.50 * (ankle_dist - knee_dist)
        if knee_dist is not None:
            return knee_dist * 1.28
        return max(torso_h * 2.25, torso_h + ext * sw)

    if knee_dist is not None:
        return knee_dist * 1.05
    return max(torso_h * (1.0 + cfg.dress_hem_drop_ratio), torso_h + max(0.75, ext) * sw)


def _compute_collar_top_offset(
    sh_center: np.ndarray,
    sw: float,
    kp: dict[str, tuple[float, float]],
    mask_y_top: float | None = None,
) -> float:
    """Place collar top cleanly at the neck base, covering old shirt collars without touching chin."""
    y_collar_top = -0.30 * sw
    if mask_y_top is not None:
        cand_top = mask_y_top - float(sh_center[1])
        if -0.36 * sw <= cand_top <= -0.16 * sw:
            y_collar_top = min(y_collar_top, cand_top)
    if "nose" in kp:
        nose_off = float(kp["nose"][1]) - float(sh_center[1])
        y_collar_top = max(y_collar_top, nose_off + 0.38 * abs(nose_off))
    return float(y_collar_top)


def _compute_top_hem_offset(
    garment: LoadedGarment,
    torso_h: float,
    sw: float,
    sh_center: np.ndarray,
    mask_y_bottom: float | None = None,
) -> float:
    """Compute realistic garment hem Y offset from shoulder center matching short/regular/long cuts."""
    hem_extension = _top_hem_extension_ratio(garment)
    if hem_extension < 0.0:
        return float(max(0.74 * torso_h, torso_h + hem_extension * sw))

    y_hem = torso_h + (0.02 + hem_extension) * sw
    if mask_y_bottom is not None and hem_extension == 0.0:
        mask_reach = (mask_y_bottom - float(sh_center[1])) + 2.0
        if (torso_h - 0.04 * sw) <= mask_reach <= (torso_h + 0.05 * sw):
            y_hem = 0.5 * y_hem + 0.5 * mask_reach
    return float(y_hem)


@dataclass
class ArticulatedPartGeometry:
    """Target pose-following warp correspondence for a single garment sub-part (torso/sleeve/pelvis/leg)."""

    name: str
    src_points: np.ndarray  # float32 (K, 2) in garment RGBA space
    dst_points: np.ndarray  # float32 (K, 2) in target frame (H, W) space
    z_order: int = 0


@dataclass
class AlignmentGeometry:
    """Computed target body geometry and garment-to-body warp correspondence."""

    target_height: int
    target_width: int
    clothing_type: str
    src_points: np.ndarray  # float32 (N, 2) in garment RGBA space
    dst_points: np.ndarray  # float32 (N, 2) in target frame (H, W) space
    control_labels: list[str]
    keypoints_px: dict[str, tuple[float, float]]  # Canonical body keypoints in (H, W) pixels
    keypoints_norm: dict[str, tuple[float, float]]  # Canonical body keypoints normalized [0..1]
    torso_anchors: dict[str, Any]  # Structured anchors & dimensions for AI models / Try-On
    shoulder_width_px: float
    torso_height_px: float
    shoulder_tilt_deg: float
    hips_estimated: bool
    roi_bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) clamped to target canvas
    valid: bool = True
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    articulated_parts: list[ArticulatedPartGeometry] = field(default_factory=list)


def _extract_xy(val: Any, width: int, height: int, normalized: bool) -> tuple[float, float] | None:
    """Extract (x_px, y_px) from tuple, LandmarkPoint, or 01_Computer_Vision serialized dict."""
    if val is None:
        return None
    if hasattr(val, "pixel_x") and hasattr(val, "pixel_y"):
        if hasattr(val, "visible") and not bool(getattr(val, "visible")):
            return None
        if normalized and hasattr(val, "x") and hasattr(val, "y"):
            return float(val.x) * width, float(val.y) * height
        return float(val.pixel_x), float(val.pixel_y)

    if isinstance(val, dict):
        if "visible" in val and not bool(val["visible"]):
            return None
        if not normalized and isinstance(val.get("pixel"), dict):
            px = val["pixel"]
            return float(px["x"]), float(px["y"])
        if isinstance(val.get("normalized"), dict):
            nm = val["normalized"]
            return float(nm["x"]) * width, float(nm["y"]) * height
        if "x" in val and "y" in val:
            x, y = float(val["x"]), float(val["y"])
            return (x * width, y * height) if normalized else (x, y)
        return None

    try:
        x, y = float(val[0]), float(val[1])
    except (TypeError, IndexError, KeyError, ValueError):
        return None
    return (x * width, y * height) if normalized else (x, y)


def normalize_body_keypoints(
    keypoints_source: Any,
    target_shape: tuple[int, int],
    transform_info: dict[str, int | float] | None = None,
    normalized: bool = False,
) -> dict[str, tuple[float, float]]:
    """Unwrap keypoints from 01_Computer_Vision (FrameResult / to_handoff_tuple), 02_IP, or flat dicts.

    If `transform_info` (from 02_Image_Processing.resize_with_padding) is provided, source pixel
    coordinates are projected into the resized target canvas automatically.
    """
    target_h, target_w = int(target_shape[0]), int(target_shape[1])
    if not keypoints_source:
        return {}

    src_w = int(transform_info["src_width"]) if transform_info and "src_width" in transform_info else target_w
    src_h = int(transform_info["src_height"]) if transform_info and "src_height" in transform_info else target_h

    entries: list[tuple[str, Any]] = []
    if hasattr(keypoints_source, "landmarks") and isinstance(getattr(keypoints_source, "landmarks"), dict):
        entries.extend(keypoints_source.landmarks.items())
        derived = getattr(keypoints_source, "derived_anchors", None)
        if isinstance(derived, dict):
            entries.extend(derived.items())
    elif isinstance(keypoints_source, dict):
        # Grouped keys (lowest priority fallback)
        group_map = (
            ("shoulders", {"left": "left_shoulder", "right": "right_shoulder", "center": "shoulder_center"}),
            ("hips", {"left": "left_hip", "right": "right_hip", "center": "hip_center"}),
            ("elbows", {"left": "left_elbow", "right": "right_elbow"}),
            ("wrists", {"left": "left_wrist", "right": "right_wrist"}),
        )
        for grp_k, sub_map in group_map:
            grp = keypoints_source.get(grp_k)
            if isinstance(grp, dict):
                for sub_k, canonical in sub_map.items():
                    if sub_k in grp and grp[sub_k] is not None:
                        entries.append((canonical, grp[sub_k]))

        if isinstance(keypoints_source.get("landmarks_33"), dict):
            entries.extend(keypoints_source["landmarks_33"].items())
        if isinstance(keypoints_source.get("derived_anchors"), dict):
            entries.extend(keypoints_source["derived_anchors"].items())

        meta_keys = {
            "person_detected",
            "overall_confidence",
            "human_detection",
            "tracking",
            "torso_metrics",
            "shoulders",
            "hips",
            "elbows",
            "wrists",
            "derived_anchors",
            "landmarks_33",
        }
        for k, v in keypoints_source.items():
            if k not in meta_keys:
                entries.append((k, v))

    scale = float(transform_info["scale"]) if transform_info and "scale" in transform_info else 1.0
    pad_left = float(transform_info["pad_left"]) if transform_info and "pad_left" in transform_info else 0.0
    pad_top = float(transform_info["pad_top"]) if transform_info and "pad_top" in transform_info else 0.0

    out: dict[str, tuple[float, float]] = {}
    for name, raw_val in entries:
        xy = _extract_xy(raw_val, src_w, src_h, normalized=normalized)
        if xy is None:
            continue
        x, y = xy
        if transform_info is not None:
            x = x * scale + pad_left
            y = y * scale + pad_top
        out[name] = (float(x), float(y))
    return out


def _infer_fallback_shoulders_from_mask(
    mask: np.ndarray | None,
    target_h: int,
    target_w: int,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Fallback shoulder/hip estimates from clothing_mask or person_mask when pose is absent."""
    if mask is not None and np.any(mask > 0):
        ys, xs = np.where(mask > 0)
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        cx = 0.5 * (x0 + x1)
        bw = max(30.0, x1 - x0)
        bh = max(40.0, y1 - y0)
        ls = (cx - 0.36 * bw, y0 + 0.14 * bh)
        rs = (cx + 0.36 * bw, y0 + 0.14 * bh)
        lh = (cx - 0.30 * bw, y0 + 0.86 * bh)
        rh = (cx + 0.30 * bw, y0 + 0.86 * bh)
        return ls, rs, lh, rh

    # Neutral centered fallback
    cx, cy = target_w * 0.5, target_h * 0.45
    sw = target_w * 0.28
    th = sw * 1.45
    return (
        (cx - 0.5 * sw, cy - 0.45 * th),
        (cx + 0.5 * sw, cy - 0.45 * th),
        (cx - 0.42 * sw, cy + 0.55 * th),
        (cx + 0.42 * sw, cy + 0.55 * th),
    )


def _order_left_right(
    pt_a: tuple[float, float],
    pt_b: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Order a bilateral landmark pair by image X (viewer-left, viewer-right) to prevent mirror twist."""
    return (pt_a, pt_b) if pt_a[0] <= pt_b[0] else (pt_b, pt_a)


def _build_local_frame(
    left_pt: tuple[float, float],
    right_pt: tuple[float, float],
    down_vec: np.ndarray,
    max_rot_deg: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build orthonormal (u_right, v_down) torso basis vectors and clamped tilt angle in degrees."""
    dx = right_pt[0] - left_pt[0]
    dy = right_pt[1] - left_pt[1]
    length = max(1e-5, math.hypot(dx, dy))
    raw_angle = math.degrees(math.atan2(dy, dx))
    clamped_angle = float(np.clip(raw_angle, -max_rot_deg, max_rot_deg))
    rad = math.radians(clamped_angle)
    u_right = np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)

    # Perpendicular downward axis aligned with torso vector
    v_perp = np.array([-u_right[1], u_right[0]], dtype=np.float32)
    if float(np.dot(v_perp, down_vec)) < 0.0:
        v_perp = -v_perp
    v_norm = float(np.linalg.norm(down_vec))
    if v_norm > 1e-3:
        v_blend = 0.75 * (down_vec / v_norm) + 0.25 * v_perp
        v_down = (v_blend / max(1e-5, float(np.linalg.norm(v_blend)))).astype(np.float32)
    else:
        v_down = v_perp
    return u_right, v_down, clamped_angle


class TemporalAlignmentSmoother:
    """Adaptive velocity-aware smoother (deadband + EMA) that stops landmark tremor without motion lag."""

    def __init__(self, alpha: float = 0.55) -> None:
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self._prev_by_key: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._prev_by_key.clear()

    def smooth(self, dst_points: np.ndarray, key: str = "main") -> np.ndarray:
        cur = dst_points.astype(np.float32)
        prev = self._prev_by_key.get(key)
        if prev is None or prev.shape != cur.shape or self.alpha >= 0.999:
            self._prev_by_key[key] = cur.copy()
            return self._prev_by_key[key].copy()

        # Measure per-frame displacement in pixels: kill sub-2px webcam tremor, stay snappy on real movement
        disp = float(np.mean(np.linalg.norm(cur - prev, axis=1)))
        if disp < 1.8:
            eff_alpha = min(0.10, self.alpha * 0.20)
        elif disp < 9.0:
            t = (disp - 1.8) / 7.2
            eff_alpha = 0.12 + t * (min(0.45, self.alpha) - 0.12)
        else:
            eff_alpha = min(0.70, max(self.alpha, 0.55))

        blended = eff_alpha * cur + (1.0 - eff_alpha) * prev
        self._prev_by_key[key] = blended.astype(np.float32)
        return self._prev_by_key[key].copy()


class GarmentAligner:
    """Computes anatomically accurate garment-to-body target control meshes."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config
        self._smoother = TemporalAlignmentSmoother(alpha=config.alignment_smoothing_alpha)

    def reset_temporal_state(self) -> None:
        self._smoother.reset()

    def align(
        self,
        garment: LoadedGarment,
        keypoints_source: Any,
        target_shape: tuple[int, int],
        clothing_mask: np.ndarray | None = None,
        transform_info: dict[str, int | float] | None = None,
        keypoints_normalized: bool = False,
        apply_temporal_smoothing: bool = False,
    ) -> AlignmentGeometry:
        """Compute exact 12-point garment -> body target geometry in target_shape (H, W)."""
        target_h, target_w = int(target_shape[0]), int(target_shape[1])
        kp = normalize_body_keypoints(
            keypoints_source,
            target_shape=(target_h, target_w),
            transform_info=transform_info,
            normalized=keypoints_normalized,
        )

        # Resolve shoulders & hips with full close-up safety
        hips_estimated = False
        notes = ""
        if "left_shoulder" in kp and "right_shoulder" in kp:
            sh_l, sh_r = _order_left_right(kp["left_shoulder"], kp["right_shoulder"])
            sh_center = (0.5 * (sh_l[0] + sh_r[0]), 0.5 * (sh_l[1] + sh_r[1]))
            sw = max(20.0, float(math.hypot(sh_r[0] - sh_l[0], sh_r[1] - sh_l[1])))

            if "left_hip" in kp and "right_hip" in kp:
                hip_l, hip_r = _order_left_right(kp["left_hip"], kp["right_hip"])
            elif "hip_center" in kp:
                # Reuse 01_Computer_Vision's close-up estimated hip_center
                hips_estimated = True
                notes = "ESTIMATED_HIPS_FROM_CV"
                hc = kp["hip_center"]
                half_hw = 0.42 * sw
                hip_l = (hc[0] - half_hw, hc[1])
                hip_r = (hc[0] + half_hw, hc[1])
            else:
                hips_estimated = True
                notes = "ESTIMATED_HIPS_FROM_SHOULDERS"
                est_th = self.config.closeup_torso_height_ratio * sw
                half_hw = 0.42 * sw
                hip_l = (sh_center[0] - half_hw, sh_center[1] + est_th)
                hip_r = (sh_center[0] + half_hw, sh_center[1] + est_th)
        else:
            hips_estimated = True
            notes = "FALLBACK_MASK_OR_CENTER"
            sh_l, sh_r, hip_l, hip_r = _infer_fallback_shoulders_from_mask(
                clothing_mask, target_h, target_w
            )
            sh_center = (0.5 * (sh_l[0] + sh_r[0]), 0.5 * (sh_l[1] + sh_r[1]))
            sw = max(20.0, float(math.hypot(sh_r[0] - sh_l[0], sh_r[1] - sh_l[1])))

        hip_center = (0.5 * (hip_l[0] + hip_r[0]), 0.5 * (hip_l[1] + hip_r[1]))
        down_vec = np.array(
            [hip_center[0] - sh_center[0], hip_center[1] - sh_center[1]], dtype=np.float32
        )
        raw_torso_h = float(np.linalg.norm(down_vec))
        # Guard against degenerate/collapsed hip estimates on tight crops
        min_torso_h = 0.95 * sw
        if raw_torso_h < min_torso_h:
            hips_estimated = True
            est_th = self.config.closeup_torso_height_ratio * sw
            down_vec = np.array([0.0, est_th], dtype=np.float32)
            hip_center = (sh_center[0], sh_center[1] + est_th)
            hip_l = (hip_center[0] - 0.42 * sw, hip_center[1])
            hip_r = (hip_center[0] + 0.42 * sw, hip_center[1])
            torso_h = est_th
        else:
            torso_h = raw_torso_h

        u_right, v_down, tilt_deg = _build_local_frame(
            sh_l, sh_r, down_vec, max_rot_deg=self.config.max_rotation_deg
        )

        # Compute aspect-preserving target width & height anchored to clothing_mask when available
        hw = max(0.70 * sw, float(math.hypot(hip_r[0] - hip_l[0], hip_r[1] - hip_l[1])))
        chest_center = (
            sh_center[0] + 0.30 * (hip_center[0] - sh_center[0]),
            sh_center[1] + 0.30 * (hip_center[1] - sh_center[1]),
        )
        waist_center = (
            sh_center[0] + 0.82 * (hip_center[0] - sh_center[0]),
            sh_center[1] + 0.82 * (hip_center[1] - sh_center[1]),
        )

        # Refine shoulder/chest width & collar/hem vertical reach cleanly from Metwally's clothing_mask
        mask_w_sh = 0.0
        mask_w_mid = 0.0
        mask_y_top: float | None = None
        mask_y_bottom: float | None = None
        if clothing_mask is not None and np.any(clothing_mask > 0):
            sh_y_i = int(np.clip(round(sh_center[1]), 0, target_h - 1))
            sh_band = clothing_mask[max(0, sh_y_i - 8) : min(target_h, sh_y_i + 9), :]
            xs_sh = np.where(sh_band > 0)[1]
            if len(xs_sh) >= 10:
                cand_sh = float(xs_sh.max() - xs_sh.min())
                if 0.90 * sw <= cand_sh <= 2.2 * sw:
                    mask_w_sh = cand_sh

            mid_y = int(np.clip(round(0.5 * (sh_center[1] + hip_center[1])), 0, target_h - 1))
            band = clothing_mask[max(0, mid_y - 8) : min(target_h, mid_y + 9), :]
            xs_m = np.where(band > 0)[1]
            if len(xs_m) >= 10:
                cand_w = float(xs_m.max() - xs_m.min())
                if 0.85 * sw <= cand_w <= 2.2 * sw:
                    mask_w_mid = cand_w

            ys_m, xs_all = np.where(clothing_mask > 0)
            if len(ys_m) >= 20:
                # Sample top neckline strictly inside central torso columns to ignore stray collar tips/hoods
                central = np.abs(xs_all - sh_center[0]) <= 0.55 * sw
                if np.count_nonzero(central) >= 20:
                    mask_y_top = float(np.percentile(ys_m[central], 2))
                else:
                    mask_y_top = float(np.percentile(ys_m, 2))
                mask_y_bottom = float(np.percentile(ys_m, 99))

        ctype = garment.clothing_type
        dst_pts = self._build_target_mesh(
            garment=garment,
            ctype=ctype,
            sh_center=np.array(sh_center, dtype=np.float32),
            hip_center=np.array(hip_center, dtype=np.float32),
            u_right=u_right,
            v_down=v_down,
            sw=sw,
            hw=hw,
            torso_h=torso_h,
            kp=kp,
            mask_w_sh=mask_w_sh,
            mask_w_mid=mask_w_mid,
            # On live video, anchor vertically to the smooth pose skeleton so async mask ticks never bounce
            mask_y_top=None if apply_temporal_smoothing else mask_y_top,
            mask_y_bottom=None if apply_temporal_smoothing else mask_y_bottom,
        )

        if apply_temporal_smoothing:
            dst_pts = self._smoother.smooth(dst_pts, key="main")

        articulated_parts = self._build_articulated_parts(
            garment=garment,
            ctype=ctype,
            sh_l=sh_l,
            sh_r=sh_r,
            sh_center=np.array(sh_center, dtype=np.float32),
            hip_l=hip_l,
            hip_r=hip_r,
            hip_center=np.array(hip_center, dtype=np.float32),
            u_right=u_right,
            v_down=v_down,
            sw=sw,
            hw=hw,
            torso_h=torso_h,
            kp=kp,
            mask_y_top=None if apply_temporal_smoothing else mask_y_top,
            mask_y_bottom=None if apply_temporal_smoothing else mask_y_bottom,
        )
        if apply_temporal_smoothing and articulated_parts:
            for part in articulated_parts:
                part.dst_points = self._smoother.smooth(part.dst_points, key=f"part_{part.name}")

        # Canonical normalized keypoints [0..1]
        inv_w = 1.0 / float(max(1, target_w))
        inv_h = 1.0 / float(max(1, target_h))
        kp_enriched = dict(kp)
        kp_enriched.setdefault("shoulder_center", sh_center)
        kp_enriched.setdefault("chest", chest_center)
        kp_enriched.setdefault("waist", waist_center)
        kp_enriched.setdefault("hip_center", hip_center)
        kp_norm = {
            k: (round(v[0] * inv_w, 6), round(v[1] * inv_h, 6)) for k, v in kp_enriched.items()
        }

        all_dst = (
            np.vstack([dst_pts] + [p.dst_points for p in articulated_parts])
            if articulated_parts
            else dst_pts
        )
        x1 = int(np.clip(math.floor(float(all_dst[:, 0].min())), 0, target_w - 1))
        y1 = int(np.clip(math.floor(float(all_dst[:, 1].min())), 0, target_h - 1))
        x2 = int(np.clip(math.ceil(float(all_dst[:, 0].max())), 0, target_w - 1))
        y2 = int(np.clip(math.ceil(float(all_dst[:, 1].max())), 0, target_h - 1))

        torso_anchors = {
            "left_shoulder": sh_l,
            "right_shoulder": sh_r,
            "shoulder_center": sh_center,
            "chest": chest_center,
            "waist": waist_center,
            "left_hip": hip_l,
            "right_hip": hip_r,
            "hip_center": hip_center,
            "shoulder_width_px": round(sw, 2),
            "torso_height_px": round(torso_h, 2),
            "shoulder_tilt_deg": round(tilt_deg, 2),
            "hips_estimated": hips_estimated,
        }

        return AlignmentGeometry(
            target_height=target_h,
            target_width=target_w,
            clothing_type=ctype,
            src_points=garment.control_points.copy(),
            dst_points=dst_pts.astype(np.float32),
            control_labels=list(garment.control_labels),
            keypoints_px=kp_enriched,
            keypoints_norm=kp_norm,
            torso_anchors=torso_anchors,
            shoulder_width_px=sw,
            torso_height_px=torso_h,
            shoulder_tilt_deg=tilt_deg,
            hips_estimated=hips_estimated,
            roi_bbox=(x1, y1, x2, y2),
            valid=True,
            notes=notes,
            articulated_parts=articulated_parts,
        )

    @staticmethod
    def _unit_vec(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n < 1e-4:
            return fallback.astype(np.float32)
        return (v / n).astype(np.float32)

    @staticmethod
    def _outward_perp(d: np.ndarray, viewer_side: str) -> np.ndarray:
        """Continuous singularity-free 2D outward normal for viewer-left / viewer-right limb vectors."""
        # Image coords (+X right, +Y down):
        # For d=(0, +1) downward: viewer-left outward=(-1, 0)=(-dy, +dx), viewer-right outward=(+1, 0)=(+dy, -dx)
        if viewer_side == "left":
            return np.array([-d[1], d[0]], dtype=np.float32)
        return np.array([d[1], -d[0]], dtype=np.float32)

    def _build_articulated_parts(
        self,
        garment: LoadedGarment,
        ctype: str,
        sh_l: tuple[float, float],
        sh_r: tuple[float, float],
        sh_center: np.ndarray,
        hip_l: tuple[float, float],
        hip_r: tuple[float, float],
        hip_center: np.ndarray,
        u_right: np.ndarray,
        v_down: np.ndarray,
        sw: float,
        hw: float,
        torso_h: float,
        kp: dict[str, tuple[float, float]],
        mask_y_top: float | None = None,
        mask_y_bottom: float | None = None,
    ) -> list[ArticulatedPartGeometry]:
        """Build 3-part pose-following limb meshes (torso+sleeves or pelvis+legs) for ANY pose & age."""
        if not garment.parts:
            return []

        cfg = self.config

        # --- CASE 1: Long-Sleeve Tops / Outerwear (torso + left_sleeve + right_sleeve) ---
        if ctype != "Bottoms" and {"torso", "left_sleeve", "right_sleeve"}.issubset(garment.parts.keys()):
            # Pair viewer-left / viewer-right MediaPipe arm chains cleanly (mirror-invariant!)
            mp_left_is_viewer_left = (
                "left_shoulder" in kp
                and "right_shoulder" in kp
                and kp["left_shoulder"][0] <= kp["right_shoulder"][0]
            )
            vl_pfx = "left" if mp_left_is_viewer_left else "right"
            vr_pfx = "right" if mp_left_is_viewer_left else "left"

            # 1. Tailored full-shoulder torso mesh (covers collar + both shoulders cleanly in one piece!)
            if ctype == "Dresses":
                y_hem = _compute_dress_length_px(garment, torso_h, sw, sh_center, kp, cfg)
            else:
                y_hem = _compute_top_hem_offset(garment, torso_h, sw, sh_center, mask_y_bottom=mask_y_bottom)

            y_collar_top = _compute_collar_top_offset(sh_center, sw, kp, mask_y_top=mask_y_top)

            span = max(0.74 * torso_h, y_hem - y_collar_top)
            torso_w = max(sw * 1.10, hw * 1.26)
            sh_cap_w = max(sw * 1.28, torso_w * 1.06)
            hem_w = torso_w * (1.16 if ctype == "Dresses" else 0.98)
            t_rows = [
                (y_collar_top + 0.14 * span, 0.5 * sh_cap_w),
                (y_collar_top + 0.38 * span, 0.5 * torso_w * 1.00),
                (y_collar_top + 0.70 * span, 0.5 * torso_w * 0.97),
                (y_collar_top + 0.96 * span, 0.5 * hem_w),
            ]
            torso_dst_list: list[np.ndarray] = []
            for y_off, half_w in t_rows:
                c = sh_center + y_off * v_down
                torso_dst_list.extend([c - half_w * u_right, c, c + half_w * u_right])
            torso_dst = np.stack(torso_dst_list, axis=0).astype(np.float32)

            sh_cap_l = np.array(sh_l, dtype=np.float32)
            sh_cap_r = np.array(sh_r, dtype=np.float32)

            results: list[ArticulatedPartGeometry] = [
                ArticulatedPartGeometry(
                    name="torso",
                    src_points=garment.parts["torso"].control_points.copy(),
                    dst_points=torso_dst,
                    z_order=garment.parts["torso"].z_order,
                )
            ]

            for viewer_side, pfx, sh_pt, sign_out in (
                ("left", vl_pfx, sh_cap_l, -1.0),
                ("right", vr_pfx, sh_cap_r, 1.0),
            ):
                part = garment.parts[f"{viewer_side}_sleeve"]
                el_raw = kp.get(f"{pfx}_elbow")
                wr_raw = kp.get(f"{pfx}_wrist")

                if el_raw is not None:
                    el_pt = np.array(el_raw, dtype=np.float32)
                else:
                    el_pt = sh_pt + 0.52 * torso_h * v_down + (sign_out * 0.12 * sw) * u_right

                if wr_raw is not None:
                    wr_pt = np.array(wr_raw, dtype=np.float32)
                else:
                    d_fallback = self._unit_vec(el_pt - sh_pt, v_down)
                    wr_pt = el_pt + 0.45 * torso_h * d_fallback

                # Stop cuff right at wrist bone (leave palm & fingers uncovered)
                cuff_pt = el_pt + 0.94 * (wr_pt - el_pt)
                bi_pt = sh_pt + 0.14 * (el_pt - sh_pt)
                d_up = self._unit_vec(el_pt - sh_pt, v_down)
                d_lo = self._unit_vec(cuff_pt - el_pt, d_up)
                n_up = self._outward_perp(d_up, viewer_side)
                n_lo = self._outward_perp(d_lo, viewer_side)
                n_el = self._unit_vec(n_up + n_lo, n_up)

                # Slim, anatomically tailored sleeve taper (flush with shoulder cap — zero ballooning!)
                r_bi_out = 0.18 * sw
                r_bi_in = 0.20 * sw
                r_el = 0.16 * sw
                r_wr = 0.135 * sw

                dst_bi_out = bi_pt + r_bi_out * n_up
                dst_bi_in = bi_pt - r_bi_in * n_up
                dst_el_out = el_pt + r_el * n_el
                dst_el_in = el_pt - r_el * n_el
                dst_wr_out = cuff_pt + r_wr * n_lo
                dst_wr_in = cuff_pt - r_wr * n_lo

                sleeve_dst = np.stack(
                    [dst_bi_out, dst_bi_in, dst_el_out, dst_el_in, dst_wr_out, dst_wr_in],
                    axis=0,
                ).astype(np.float32)

                results.append(
                    ArticulatedPartGeometry(
                        name=f"{viewer_side}_sleeve",
                        src_points=part.control_points.copy(),
                        dst_points=sleeve_dst,
                        z_order=part.z_order,
                    )
                )
            return results

        # --- CASE 2: Bottoms / Pants / Jeans (pelvis + left_leg + right_leg) ---
        if ctype == "Bottoms" and {"pelvis", "left_leg", "right_leg"}.issubset(garment.parts.keys()):
            mp_left_is_viewer_left = (
                "left_hip" in kp and "right_hip" in kp and kp["left_hip"][0] <= kp["right_hip"][0]
            )
            vl_pfx = "left" if mp_left_is_viewer_left else "right"
            vr_pfx = "right" if mp_left_is_viewer_left else "left"

            leg_len = cfg.bottom_length_ratio * torso_h
            if "left_ankle" in kp and "right_ankle" in kp:
                ankle_y = 0.5 * (kp["left_ankle"][1] + kp["right_ankle"][1])
                measured = ankle_y - float(hip_center[1])
                if measured > 0.55 * torso_h:
                    leg_len = measured
            elif "left_knee" in kp and "right_knee" in kp:
                knee_y = 0.5 * (kp["left_knee"][1] + kp["right_knee"][1])
                measured = (knee_y - float(hip_center[1])) * 1.92
                if measured > 0.55 * torso_h:
                    leg_len = measured

            # 1. Pelvis / Waistband (6 pts: waist 3 + crotch/hip 3) aligned cleanly at real belt line
            w_waist = max(hw * 1.56, sw * 1.04)
            w_pelvis = max(hw * 1.72, sw * 1.12)
            waist_y_off = -0.05 * torso_h
            if mask_y_top is not None:
                cand_w = mask_y_top - float(hip_center[1])
                if -0.06 * torso_h <= cand_w <= 0.16 * torso_h:
                    waist_y_off = cand_w - 2.0
            waist_c = hip_center + waist_y_off * v_down
            crotch_c = hip_center + 0.17 * leg_len * v_down
            thigh_y_c = hip_center + 0.215 * leg_len * v_down

            pelvis_l = crotch_c - 0.5 * w_pelvis * u_right
            pelvis_r = crotch_c + 0.5 * w_pelvis * u_right
            pelvis_dst = np.stack(
                [
                    waist_c - 0.5 * w_waist * u_right,
                    waist_c,
                    waist_c + 0.5 * w_waist * u_right,
                    pelvis_l,
                    crotch_c,
                    pelvis_r,
                ],
                axis=0,
            ).astype(np.float32)

            results = [
                ArticulatedPartGeometry(
                    name="pelvis",
                    src_points=garment.parts["pelvis"].control_points.copy(),
                    dst_points=pelvis_dst,
                    z_order=garment.parts["pelvis"].z_order,
                )
            ]

            for viewer_side, pfx, hip_pt, sign_out in (
                ("left", vl_pfx, np.array(hip_l, dtype=np.float32), -1.0),
                ("right", vr_pfx, np.array(hip_r, dtype=np.float32), 1.0),
            ):
                part = garment.parts[f"{viewer_side}_leg"]
                kn_raw = kp.get(f"{pfx}_knee")
                an_raw = kp.get(f"{pfx}_ankle")

                # Upper thigh quad spans cleanly from outer thigh edge to 6% across crotch midline (zero inner-thigh gap!)
                thigh_out = thigh_y_c + (sign_out * 0.5 * w_pelvis) * u_right
                thigh_in = thigh_y_c - (sign_out * 0.06 * hw) * u_right
                thigh_center = 0.5 * (thigh_out + thigh_in)
                if kn_raw is not None:
                    kn_pt = np.array(kn_raw, dtype=np.float32)
                else:
                    kn_pt = hip_pt + 0.52 * leg_len * v_down + (sign_out * 0.04 * hw) * u_right

                if an_raw is not None:
                    an_pt = np.array(an_raw, dtype=np.float32)
                else:
                    d_fb = self._unit_vec(kn_pt - hip_pt, v_down)
                    an_pt = kn_pt + 0.48 * leg_len * d_fb

                # Stop cuff cleanly at the ankle so shoes/sneakers stay visible
                hem_pt = kn_pt + 0.96 * (an_pt - kn_pt)
                d_up = self._unit_vec(kn_pt - thigh_center, v_down)
                d_lo = self._unit_vec(hem_pt - kn_pt, d_up)
                n_up = self._outward_perp(d_up, viewer_side)
                n_lo = self._outward_perp(d_lo, viewer_side)
                n_kn = self._unit_vec(n_up + n_lo, n_up)

                # Generous tailored pant-leg width covering underlying jeans cleanly from thigh to cuff
                r_kn = max(0.43 * hw, 0.26 * sw)
                r_an = max(0.34 * hw, 0.21 * sw)

                dst_kn_out = kn_pt + r_kn * n_kn
                dst_kn_in = kn_pt - r_kn * n_kn
                dst_an_out = hem_pt + r_an * n_lo
                dst_an_in = hem_pt - r_an * n_lo

                leg_dst = np.stack(
                    [thigh_out, thigh_in, dst_kn_out, dst_kn_in, dst_an_out, dst_an_in],
                    axis=0,
                ).astype(np.float32)

                results.append(
                    ArticulatedPartGeometry(
                        name=f"{viewer_side}_leg",
                        src_points=part.control_points.copy(),
                        dst_points=leg_dst,
                        z_order=part.z_order,
                    )
                )
            return results

        return []

    def _build_target_mesh(
        self,
        garment: LoadedGarment,
        ctype: str,
        sh_center: np.ndarray,
        hip_center: np.ndarray,
        u_right: np.ndarray,
        v_down: np.ndarray,
        sw: float,
        hw: float,
        torso_h: float,
        kp: dict[str, tuple[float, float]],
        mask_w_sh: float = 0.0,
        mask_w_mid: float = 0.0,
        mask_y_top: float | None = None,
        mask_y_bottom: float | None = None,
    ) -> np.ndarray:
        """Build 12 ordered target points preserving real garment proportions on the user's skeleton."""
        cfg = self.config
        src_pts = garment.control_points
        # Measure the garment's own 4-row widths (left -> right) so TPS preserves tailored silhouette
        # without ever flaring a slim polo waist over hanging arms or squashing sleeves.
        g_row_widths = [
            max(8.0, float(src_pts[r * 3 + 2, 0] - src_pts[r * 3, 0]))
            for r in range(4)
        ]

        if ctype == "Bottoms":
            # Waist -> Hip -> Knee -> Ankle/Hem
            leg_len = cfg.bottom_length_ratio * torso_h
            if "left_ankle" in kp and "right_ankle" in kp:
                ankle_y = 0.5 * (kp["left_ankle"][1] + kp["right_ankle"][1])
                measured = ankle_y - hip_center[1]
                if measured > 0.5 * torso_h:
                    leg_len = measured
            elif "left_knee" in kp and "right_knee" in kp:
                knee_y = 0.5 * (kp["left_knee"][1] + kp["right_knee"][1])
                measured = (knee_y - hip_center[1]) * 1.95
                if measured > 0.5 * torso_h:
                    leg_len = measured

            w_top = max(hw * cfg.bottom_waist_expand_ratio, sw * 0.95)
            g_ref = max(8.0, g_row_widths[0])
            ratios = [float(np.clip(gw / g_ref, 0.70, 1.35)) for gw in g_row_widths]
            rows = [
                (-cfg.bottom_waist_lift_ratio * torso_h, 0.5 * w_top * ratios[0]),
                (0.22 * leg_len, 0.5 * w_top * ratios[1]),
                (0.62 * leg_len, 0.5 * w_top * ratios[2]),
                (1.00 * leg_len, 0.5 * w_top * ratios[3]),
            ]
            origin = hip_center
        elif ctype == "Dresses":
            y_collar_top = _compute_collar_top_offset(sh_center, sw, kp, mask_y_top=mask_y_top)
            dress_len = _compute_dress_length_px(garment, torso_h, sw, sh_center, kp, cfg)
            span = max(torso_h * 1.25, dress_len - y_collar_top)

            waist_base = max(sw * 1.08, hw * 1.26)
            g_upper_ref = max(8.0, max(g_row_widths[0], 0.72 * g_row_widths[1]))
            g_mid_ref = max(8.0, g_row_widths[2])
            w_sh = float(np.clip(sw * 1.28, sw * 1.22, sw * 1.38))
            w_chest = float(np.clip(sw * 1.26 * (g_row_widths[1] / g_upper_ref), sw * 1.18, sw * 1.48))
            w_waist = float(np.clip(waist_base * (g_row_widths[2] / g_mid_ref), sw * 1.08, sw * 1.44))
            w_hem = float(np.clip(w_waist * (g_row_widths[3] / g_mid_ref), sw * 1.10, hw * 1.65))
            rows = [
                (y_collar_top + 0.10 * span, 0.5 * w_sh),
                (y_collar_top + 0.28 * span, 0.5 * w_chest),
                (y_collar_top + 0.52 * span, 0.5 * w_waist),
                (y_collar_top + 0.95 * span, 0.5 * w_hem),
            ]
            origin = sh_center
        else:
            # Tops / Outerwear / Other:
            # Distinguish long-sleeve garments (sleeves extend down through rows 2-3, so row2 >= 0.92*row0)
            # from short-sleeve garments (row2 is waist-only, narrower than shoulder-sleeve row0).
            is_long_sleeve = g_row_widths[2] >= 0.92 * g_row_widths[0]
            torso_base = max(sw * 1.08, hw * 1.24)

            if is_long_sleeve:
                # Tailored long-sleeve silhouette anchored to shoulders & body width (never ballooning out waist)
                g_upper_ref = max(8.0, max(g_row_widths[0], 0.72 * g_row_widths[1]))
                w_sh = float(np.clip(sw * 1.28 * (g_row_widths[0] / g_upper_ref), sw * 1.22, sw * 1.38))
                w_chest = float(np.clip(sw * 1.26 * (g_row_widths[1] / g_upper_ref), sw * 1.18, sw * 1.48))
                w_waist = float(np.clip(torso_base * (g_row_widths[2] / g_upper_ref), sw * 1.06, sw * 1.42))
                w_hem = float(np.clip(torso_base * (g_row_widths[3] / g_upper_ref), sw * 1.06, sw * 1.46))

                if "left_elbow" in kp and "right_elbow" in kp:
                    el_l, el_r = _order_left_right(kp["left_elbow"], kp["right_elbow"])
                    elbow_span = float(math.hypot(el_r[0] - el_l[0], el_r[1] - el_l[1]))
                    w_chest = min(w_chest, float(np.clip(elbow_span * 1.04, sw * 1.26, sw * 1.52)))
                if "left_wrist" in kp and "right_wrist" in kp:
                    wr_l, wr_r = _order_left_right(kp["left_wrist"], kp["right_wrist"])
                    wrist_span = float(math.hypot(wr_r[0] - wr_l[0], wr_r[1] - wr_l[1]))
                    w_hem = min(w_hem, float(np.clip(wrist_span * 1.05, sw * 1.20, sw * 1.50)))
            else:
                # Short-sleeve polo / t-shirt: tailored waist/hem core width + natural upper-arm sleeve coverage!
                g_waist_ref = max(8.0, 0.5 * (g_row_widths[2] + g_row_widths[3]))
                hip_taper = float(np.clip((hw / max(sw, 1.0)) / 0.76, 0.94, 1.06))
                w_sh = float(np.clip(torso_base * (g_row_widths[0] / g_waist_ref), sw * 1.30, sw * 1.50))
                w_chest = float(np.clip(torso_base * (g_row_widths[1] / g_waist_ref), sw * 1.26, sw * 1.54))
                w_waist = torso_base * float(np.clip(g_row_widths[2] / g_waist_ref, 0.92, 1.08)) * hip_taper
                w_hem = torso_base * float(np.clip(g_row_widths[3] / g_waist_ref, 0.94, 1.10)) * hip_taper

            # 2. Vertical fit: collarbone neckline -> authentic cut hem (cropped / regular / longline)
            y_hem = _compute_top_hem_offset(garment, torso_h, sw, sh_center, mask_y_bottom=mask_y_bottom)
            y_collar_top = _compute_collar_top_offset(sh_center, sw, kp, mask_y_top=mask_y_top)

            span = max(0.74 * torso_h, y_hem - y_collar_top)
            # Match garment control-point vertical fractions (14%, 38%, 70%, 96%)
            rows = [
                (y_collar_top + 0.14 * span, 0.5 * w_sh),
                (y_collar_top + 0.38 * span, 0.5 * w_chest),
                (y_collar_top + 0.70 * span, 0.5 * w_waist),
                (y_collar_top + 0.96 * span, 0.5 * w_hem),
            ]
            origin = sh_center

        pts: list[np.ndarray] = []
        for y_off, half_w in rows:
            center = origin + y_off * v_down
            left = center - half_w * u_right
            right = center + half_w * u_right
            pts.extend([left, center, right])
        return np.stack(pts, axis=0).astype(np.float32)
