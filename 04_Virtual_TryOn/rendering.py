"""Photometric garment rendering: illumination matching, 3D torso shading, and contact shadows."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

try:
    from .garment_warping import WarpedGarment
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from garment_warping import WarpedGarment
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


@dataclass
class RenderedGarment:
    """Photometrically adapted garment ready for occlusion-aware compositing."""

    rgb: np.ndarray  # (H, W, 3) uint8 RGB
    alpha: np.ndarray  # (H, W) float32 in [0.0, 1.0]
    contact_shadow: np.ndarray  # (H, W) float32 darkening factor in [0.0, 1.0]
    shading_map: np.ndarray  # (H, W) float32 multiplicative shading map
    lighting_gain: float = 1.0


def match_garment_lighting(
    garment_rgb: np.ndarray,
    garment_alpha: np.ndarray,
    person_rgb: np.ndarray,
    person_mask: np.ndarray | None = None,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> tuple[np.ndarray, float]:
    """
    Adapt garment brightness and ambient color temperature in CIE LAB space
    to match the lighting conditions of the user's frame.
    """
    g_active = garment_alpha > 0.25
    if int(np.count_nonzero(g_active)) < 32:
        return garment_rgb.copy(), 1.0

    if person_mask is not None and int(np.count_nonzero(person_mask >= 128)) >= 64:
        ref_region = person_mask >= 128
    else:
        # Exclude pure-black letterbox border pixels when estimating frame illumination
        ref_region = np.any(person_rgb > 5, axis=2)

    if int(np.count_nonzero(ref_region)) < 32:
        return garment_rgb.copy(), 1.0

    person_lab = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    garment_lab = cv2.cvtColor(garment_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Compare ambient illumination (L in [0, 255]) with conservative clamping
    person_l_mean = float(np.mean(person_lab[:, :, 0][ref_region]))
    garment_l_mean = float(np.mean(garment_lab[:, :, 0][g_active]))

    # Use a neutral mid-tone anchor so dark shirts stay dark and white shirts stay bright
    ambient_ratio = person_l_mean / 145.0
    target_gain = 1.0 + config.lighting_match_strength * (ambient_ratio - 1.0)

    # Also nudge extreme mismatches softly toward room illumination
    if garment_l_mean > 10.0:
        direct_ratio = person_l_mean / garment_l_mean
        blended_ratio = 0.70 * target_gain + 0.30 * (
            1.0 + 0.35 * config.lighting_match_strength * (direct_ratio - 1.0)
        )
        gain = float(np.clip(blended_ratio, config.min_lighting_gain, config.max_lighting_gain))
    else:
        gain = float(np.clip(target_gain, config.min_lighting_gain, config.max_lighting_gain))

    out_lab = garment_lab.copy()
    out_lab[:, :, 0] = np.clip(out_lab[:, :, 0] * gain, 0.0, 255.0)

    # Gentle ambient white-balance tint transfer on a/b chromatic channels
    if config.color_tint_strength > 0.0:
        p_a = float(np.mean(person_lab[:, :, 1][ref_region]))
        p_b = float(np.mean(person_lab[:, :, 2][ref_region]))
        tint_a = np.clip((p_a - 128.0) * config.color_tint_strength, -8.0, 8.0)
        tint_b = np.clip((p_b - 128.0) * config.color_tint_strength, -8.0, 8.0)
        out_lab[:, :, 1] = np.clip(out_lab[:, :, 1] + tint_a, 0.0, 255.0)
        out_lab[:, :, 2] = np.clip(out_lab[:, :, 2] + tint_b, 0.0, 255.0)

    matched_rgb = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return matched_rgb, round(gain, 4)


def apply_body_shading(
    garment_rgb: np.ndarray,
    garment_alpha: np.ndarray,
    person_rgb: np.ndarray,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply soft 3D cylindrical torso shading and directional light falloff
    so the warped garment wraps visually around the body instead of looking flat.
    """
    h, w = garment_alpha.shape[:2]
    ones = np.ones((h, w), dtype=np.float32)
    active = (garment_alpha > 0.25).astype(np.uint8)
    ys, xs = np.where(active > 0)
    if len(xs) < 64:
        return garment_rgb.copy(), ones

    x_min, x_max = int(xs.min()), int(xs.max())
    span_x = max(1.0, float(x_max - x_min))
    center_x = 0.5 * (x_min + x_max)

    # Estimate horizontal directional lighting bias (left brighter vs right brighter)
    gray = cv2.cvtColor(person_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mid_col = int(round(center_x))
    left_strip = gray[int(ys.min()) : int(ys.max()) + 1, x_min : max(x_min + 1, mid_col)]
    right_strip = gray[int(ys.min()) : int(ys.max()) + 1, mid_col : max(mid_col + 1, x_max + 1)]
    left_l = float(np.mean(left_strip)) if left_strip.size else 128.0
    right_l = float(np.mean(right_strip)) if right_strip.size else 128.0
    light_bias = float(np.clip((right_l - left_l) / 160.0, -0.35, 0.35))

    # 1. Cylindrical horizontal curvature falloff centered slightly toward the light source
    x_coords = np.linspace(0.0, float(w - 1), w, dtype=np.float32)
    norm_x = np.clip((x_coords - center_x) / (0.55 * span_x) - light_bias, -1.0, 1.0)
    cylindrical_1d = np.sqrt(np.maximum(0.15, 1.0 - 0.65 * (norm_x ** 2)))
    cylindrical_2d = np.broadcast_to(cylindrical_1d[None, :], (h, w)).astype(np.float32)

    # 2. Silhouette edge depth darkening via normalized distance transform
    dist = cv2.distanceTransform(active, cv2.DIST_L2, 5)
    max_dist = max(1.0, float(dist.max()))
    edge_profile = np.clip(dist / (0.35 * max_dist), 0.0, 1.0)
    edge_profile = cv2.GaussianBlur(edge_profile, (15, 15), sigmaX=0.0)

    strength = float(config.body_shading_strength)
    combined_profile = 0.65 * cylindrical_2d + 0.35 * edge_profile
    shading_map = (1.0 - strength) + strength * combined_profile
    shading_map = np.clip(shading_map, 1.0 - strength, 1.06).astype(np.float32)

    shaded = np.clip(
        garment_rgb.astype(np.float32) * shading_map[:, :, None],
        0.0,
        255.0,
    ).astype(np.uint8)
    return shaded, shading_map


def compute_contact_shadow(
    garment_alpha: np.ndarray,
    person_mask: np.ndarray | None = None,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> np.ndarray:
    """
    Compute a soft ambient-occlusion contact shadow halo immediately around the garment edge,
    restricted to the user's body silhouette so no shadow leaks onto the room background.
    """
    h, w = garment_alpha.shape[:2]
    if not config.enable_contact_shadow or config.contact_shadow_strength <= 0.0:
        return np.zeros((h, w), dtype=np.float32)

    k = max(3, int(config.contact_shadow_radius) | 1)
    # Shift shadow slightly downward (natural overhead lighting)
    shift_y = max(1, k // 5)
    shifted = np.zeros_like(garment_alpha, dtype=np.float32)
    shifted[shift_y:, :] = garment_alpha[:-shift_y, :]

    blurred = cv2.GaussianBlur(shifted, (k, k), sigmaX=0.0)
    halo = np.clip(blurred - garment_alpha, 0.0, 1.0)
    if person_mask is not None:
        person_f = (person_mask >= 128).astype(np.float32)
        halo *= person_f

    shadow = np.clip(halo * float(config.contact_shadow_strength) * 2.2, 0.0, 0.45)
    return shadow.astype(np.float32)


class GarmentRenderer:
    """Applies photometric matching, cylindrical shading, and contact shadow synthesis."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config.validate()

    def render(
        self,
        warped: WarpedGarment,
        person_rgb: np.ndarray,
        person_mask: np.ndarray | None = None,
        config: TryOnConfig | None = None,
    ) -> RenderedGarment:
        active_cfg = config if config is not None else self.config
        rgb = warped.rgb.copy()
        alpha = warped.alpha.astype(np.float32).copy()
        gain = 1.0
        shading_map = np.ones(alpha.shape[:2], dtype=np.float32)

        if float(alpha.max()) <= 1e-4:
            return RenderedGarment(
                rgb=rgb,
                alpha=alpha,
                contact_shadow=np.zeros_like(alpha),
                shading_map=shading_map,
                lighting_gain=1.0,
            )

        if active_cfg.enable_lighting_match:
            rgb, gain = match_garment_lighting(
                rgb, alpha, person_rgb, person_mask=person_mask, config=active_cfg
            )

        if active_cfg.enable_body_shading:
            rgb, shading_map = apply_body_shading(
                rgb, alpha, person_rgb, config=active_cfg
            )

        contact_shadow = compute_contact_shadow(
            alpha, person_mask=person_mask, config=active_cfg
        )
        return RenderedGarment(
            rgb=rgb,
            alpha=alpha,
            contact_shadow=contact_shadow,
            shading_map=shading_map,
            lighting_gain=gain,
        )
