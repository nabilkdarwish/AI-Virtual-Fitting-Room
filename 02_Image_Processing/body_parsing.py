"""Body part parsing adapted to men, women, youth, children, and varied body builds."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

try:
    from .human_segmentation import (
        MP_CLASS_BODY_SKIN,
        MP_CLASS_CLOTHES,
        MP_CLASS_FACE_SKIN,
        MP_CLASS_HAIR,
        MP_CLASS_OTHERS,
    )
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from .preprocessing import validate_rgb_image
except ImportError:
    from human_segmentation import (
        MP_CLASS_BODY_SKIN,
        MP_CLASS_CLOTHES,
        MP_CLASS_FACE_SKIN,
        MP_CLASS_HAIR,
        MP_CLASS_OTHERS,
    )
    from image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from preprocessing import validate_rgb_image

# Semantic label IDs for body_parse_map
LABEL_BACKGROUND = 0
LABEL_HEAD_NECK = 1
LABEL_TORSO = 2
LABEL_ARMS_HANDS = 3
LABEL_LOWER_BODY = 4


def detect_skin_mask(
    rgb_image: np.ndarray,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Detect skin-tone pixels in YCrCb color space as a fallback protection cue."""
    rgb_image = validate_rgb_image(rgb_image)
    ycrcb = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2YCrCb)
    lower = np.array(config.skin_ycrcb_lower, dtype=np.uint8)
    upper = np.array(config.skin_ycrcb_upper, dtype=np.uint8)
    skin = cv2.inRange(ycrcb, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)


def _filter_large_components(binary_mask: np.ndarray, min_area: int) -> np.ndarray:
    """Keep only connected components with area >= min_area pixels."""
    if not np.any(binary_mask):
        return binary_mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    out = np.zeros_like(binary_mask)
    for idx in range(1, num_labels):
        if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area:
            out[labels == idx] = 255
    return out


def _detect_headwear_mask(
    multiclass_map: np.ndarray | None,
    person_mask: np.ndarray | None = None,
    keypoints_dict: dict[str, Any] | None = None,
) -> np.ndarray:
    """Identify hijab/headscarf pixels strictly framing the primary user's head/face."""
    h, w = multiclass_map.shape[:2] if multiclass_map is not None else (0, 0)
    if multiclass_map is None or h == 0 or w == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    in_person = (person_mask >= 128) if (person_mask is not None and person_mask.shape == (h, w)) else np.ones((h, w), dtype=bool)
    raw_face = (multiclass_map == MP_CLASS_FACE_SKIN) & in_person
    clothes_mask = (multiclass_map == MP_CLASS_CLOTHES) & in_person

    # If pose shoulders exist, exclude any stray face detections below shoulder level (e.g. background people)
    shoulder_limit_y: float | None = None
    sw_est: float | None = None
    nose_pt: tuple[float, float] | None = None
    if keypoints_dict:
        ls = keypoints_dict.get("left_shoulder")
        rs = keypoints_dict.get("right_shoulder")
        if ls is not None and rs is not None:
            shoulder_limit_y = float(min(ls[1], rs[1]))
            sw_est = max(18.0, float(np.hypot(ls[0] - rs[0], ls[1] - rs[1])))
            raw_face = raw_face & (np.arange(h)[:, None] <= int(round(shoulder_limit_y + 0.08 * sw_est)))
        if "nose" in keypoints_dict and keypoints_dict["nose"] is not None:
            nose_pt = (float(keypoints_dict["nose"][0]), float(keypoints_dict["nose"][1]))

    if np.count_nonzero(raw_face) < 20 or not np.any(clothes_mask):
        return np.zeros((h, w), dtype=np.uint8)

    # Isolate ONLY the single primary user's face component (never merge with classmates in background!)
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(
        raw_face.astype(np.uint8) * 255, connectivity=8
    )
    if n_lbl <= 1:
        return np.zeros((h, w), dtype=np.uint8)

    best_lbl = 1
    if nose_pt is not None:
        best_dist = float("inf")
        for idx in range(1, n_lbl):
            if int(stats[idx, cv2.CC_STAT_AREA]) < 15:
                continue
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            d = float(np.hypot(cx - nose_pt[0], cy - nose_pt[1]))
            if d < best_dist:
                best_dist = d
                best_lbl = idx
    else:
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))

    face_mask = labels == best_lbl
    if np.count_nonzero(face_mask) < 20:
        return np.zeros((h, w), dtype=np.uint8)

    f_ys, f_xs = np.where(face_mask)
    fy0, fy1 = float(np.percentile(f_ys, 2)), float(np.percentile(f_ys, 98))
    fx0, fx1 = float(np.percentile(f_xs, 2)), float(np.percentile(f_xs, 98))
    fh = max(12.0, fy1 - fy0)
    fw = max(10.0, fx1 - fx0)

    ys_grid = np.arange(h)[:, None]
    xs_grid = np.arange(w)[None, :]
    in_head_cols = (xs_grid >= fx0 - 0.70 * fw) & (xs_grid <= fx1 + 0.70 * fw)
    upper_head_band = in_head_cols & (ys_grid <= fy0 + 0.45 * fh)
    upper_cloth_px = int(np.count_nonzero(clothes_mask & upper_head_band))

    # Non-hijabi outfits have virtually zero clothes pixels wrapping around the upper face/crown
    if upper_cloth_px < 100 or (upper_cloth_px / float(np.count_nonzero(face_mask))) < 0.20:
        return np.zeros((h, w), dtype=np.uint8)

    max_headwear_y = fy1 + 0.22 * fh
    if shoulder_limit_y is not None and sw_est is not None:
        max_headwear_y = min(max_headwear_y, shoulder_limit_y + 0.04 * sw_est)

    headwear_band = in_head_cols & (ys_grid <= max_headwear_y)
    return np.where(clothes_mask & headwear_band, 255, 0).astype(np.uint8)


def _infer_fallback_keypoints(
    person_mask: np.ndarray,
    multiclass_map: np.ndarray | None = None,
    headwear_mask: np.ndarray | None = None,
) -> dict[str, tuple[float, float]]:
    """Estimate landmarks adaptively from semantic cues or silhouette geometry when Pose is absent."""
    ys, xs = np.where(person_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return {}

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)
    cx = (x_min + x_max) / 2.0

    # Anchor shoulder line using semantic clothes BELOW the head/headwear (handles children & hijabs alike)
    shoulder_y = y_min + 0.19 * h
    head_bottom_y = y_min + 0.15 * h
    if multiclass_map is not None:
        head_region = (multiclass_map == MP_CLASS_HAIR) | (multiclass_map == MP_CLASS_FACE_SKIN)
        if headwear_mask is not None and np.any(headwear_mask):
            head_region = head_region | (headwear_mask > 0)
        head_ys, head_xs = np.where(head_region)
        if len(head_ys) > 20:
            head_bottom_y = float(np.percentile(head_ys, 97))
            cx = float(np.median(head_xs))
        torso_cloth = multiclass_map == MP_CLASS_CLOTHES
        if headwear_mask is not None and np.any(headwear_mask):
            torso_cloth = torso_cloth & (headwear_mask == 0)
        cloth_ys, cloth_xs = np.where(torso_cloth)
        below_head = cloth_ys > head_bottom_y
        if np.count_nonzero(below_head) > 20:
            shoulder_y = max(
                head_bottom_y + max(6.0, 0.03 * h),
                float(np.percentile(cloth_ys[below_head], 3)) + 0.03 * h,
            )
            cx = float(np.median(cloth_xs[below_head]))
    else:
        y_start = int(round(y_min + 0.08 * h))
        y_end = int(round(y_min + 0.28 * h))
        row_widths = [
            int(np.count_nonzero(person_mask[y]))
            for y in range(y_start, max(y_start + 1, y_end))
        ]
        if row_widths:
            neck_idx = int(np.argmin(row_widths))
            head_bottom_y = float(y_start + neck_idx)
            shoulder_y = float(min(y_end, head_bottom_y + max(4, int(0.04 * h))))

    head_h = max(16.0, head_bottom_y - y_min)
    # Use vertical body-to-head ratio (weight-invariant!) to distinguish full-body vs close-up
    is_tall_body = (h / head_h) >= 4.2 or (h / w) >= 1.85
    hip_y = min(y_max, y_min + (0.52 * h if is_tall_body else 0.78 * h))
    elbow_y = shoulder_y + 0.48 * (hip_y - shoulder_y)
    wrist_y = shoulder_y + 0.85 * (hip_y - shoulder_y)

    shoulder_row = int(np.clip(round(shoulder_y), 0, person_mask.shape[0] - 1))
    s_xs = np.where(person_mask[shoulder_row] > 0)[0]
    if len(s_xs) > 10:
        half_s = max(16.0, 0.32 * float(s_xs.max() - s_xs.min()))
        cx_s = float((s_xs.min() + s_xs.max()) / 2.0)
    else:
        half_s = 0.22 * w
        cx_s = cx

    return {
        "nose": (cx_s, y_min + 0.5 * head_h),
        "left_shoulder": (cx_s + half_s, shoulder_y),
        "right_shoulder": (cx_s - half_s, shoulder_y),
        "left_elbow": (cx_s + 1.35 * half_s, elbow_y),
        "right_elbow": (cx_s - 1.35 * half_s, elbow_y),
        "left_wrist": (cx_s + 1.45 * half_s, wrist_y),
        "right_wrist": (cx_s - 1.45 * half_s, wrist_y),
        "left_hip": (cx_s + 0.78 * half_s, hip_y),
        "right_hip": (cx_s - 0.78 * half_s, hip_y),
    }


def _pt_int(point: tuple[float, float]) -> tuple[int, int]:
    return (int(round(point[0])), int(round(point[1])))


def _measure_row_span(mask: np.ndarray, y: float) -> tuple[float, float, float]:
    """Return (x_min, x_max, width) of foreground pixels near row y."""
    h = mask.shape[0]
    y_idx = int(np.clip(round(y), 0, h - 1))
    y0, y1 = max(0, y_idx - 3), min(h, y_idx + 4)
    xs = np.where(mask[y0:y1] > 0)[1]
    if len(xs) < 4:
        return 0.0, 0.0, 0.0
    x0, x1 = float(xs.min()), float(xs.max())
    return x0, x1, max(1.0, x1 - x0)


def parse_body_parts(
    rgb_image: np.ndarray,
    person_mask: np.ndarray,
    keypoints_dict: dict[str, tuple[float, float]] | None = None,
    multiclass_map: np.ndarray | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Segment person_mask into head/neck, torso, arms/hands, lower body, and preserve_mask."""
    rgb_image = validate_rgb_image(rgb_image)
    h, w = rgb_image.shape[:2]
    person_bin = (person_mask >= 128).astype(np.uint8) * 255

    empty_mask = np.zeros((h, w), dtype=np.uint8)
    if not np.any(person_bin):
        return {
            "body_parse_map": empty_mask.copy(),
            "head_mask": empty_mask.copy(),
            "torso_mask": empty_mask.copy(),
            "lower_region_mask": empty_mask.copy(),
            "arms_mask": empty_mask.copy(),
            "preserve_mask": empty_mask.copy(),
            "skin_mask": empty_mask.copy(),
            "semantic_clothes_mask": empty_mask.copy(),
            "upper_body_limit_y": np.array([h], dtype=np.int32),
            "head_height_px": 0.0,
            "person_height_px": 0.0,
            "body_profile": {
                "shoulder_width_px": 0.0,
                "torso_width_px": 0.0,
                "hip_width_px": 0.0,
                "body_scale_px": 0.0,
                "body_scale_category": "none",
            },
        }

    has_pose = bool(
        keypoints_dict
        and "left_shoulder" in keypoints_dict
        and "right_shoulder" in keypoints_dict
    )
    has_multiclass = multiclass_map is not None and multiclass_map.shape == (h, w)
    headwear_mask = (
        _detect_headwear_mask(
            multiclass_map, person_mask=person_bin, keypoints_dict=keypoints_dict
        )
        if has_multiclass
        else empty_mask.copy()
    )
    fallback_kp = _infer_fallback_keypoints(
        person_bin, multiclass_map=multiclass_map, headwear_mask=headwear_mask
    )
    kp = {**fallback_kp, **(keypoints_dict or {})}

    ls = kp["left_shoulder"]
    rs = kp["right_shoulder"]
    shoulder_width = max(18.0, float(np.hypot(ls[0] - rs[0], ls[1] - rs[1])))
    shoulder_mid = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)

    has_real_hips = bool(
        keypoints_dict and ("left_hip" in keypoints_dict or "right_hip" in keypoints_dict)
    )
    if has_real_hips:
        lh = kp.get("left_hip", (ls[0], min(h - 1.0, ls[1] + 1.45 * shoulder_width)))
        rh = kp.get("right_hip", (rs[0], min(h - 1.0, rs[1] + 1.45 * shoulder_width)))
    elif keypoints_dict and "hip_center" in keypoints_dict:
        # Close-up laptop framing: reuse 01_Computer_Vision estimated hip_center when hips are clipped
        hc_y = min(h - 1.0, float(keypoints_dict["hip_center"][1]))
        lh = (ls[0], hc_y)
        rh = (rs[0], hc_y)
    else:
        lh = kp.get("left_hip", (ls[0], min(h - 1.0, ls[1] + 1.45 * shoulder_width)))
        rh = kp.get("right_hip", (rs[0], min(h - 1.0, rs[1] + 1.45 * shoulder_width)))
    hip_y = max(lh[1], rh[1])
    upper_body_limit_y = int(
        min(h - 1, round(hip_y + config.torso_bottom_pad_ratio * shoulder_width))
    )

    # Measure actual silhouette width across torso and hips (adapts to slim/heavy weights)
    ys_person, _ = np.where(person_bin > 0)
    person_y_min, person_y_max = int(ys_person.min()), int(ys_person.max())
    person_h = max(1.0, float(person_y_max - person_y_min))

    mid_torso_y = 0.5 * (shoulder_mid[1] + hip_y)
    t_x0, t_x1, torso_sil_w = _measure_row_span(person_bin, mid_torso_y)
    h_x0, h_x1, hip_sil_w = _measure_row_span(person_bin, hip_y)
    effective_torso_w = max(shoulder_width, torso_sil_w, hip_sil_w * 0.9)
    body_scale = max(24.0, 0.5 * (shoulder_width + effective_torso_w))

    ratio_w_h = effective_torso_w / max(1.0, hip_y - shoulder_mid[1])
    if ratio_w_h < 0.85:
        build_category = "slim"
    elif ratio_w_h > 1.35:
        build_category = "broad"
    else:
        build_category = "medium"

    # Semantic cues from MediaPipe Multiclass when available
    semantic_clothes_mask = empty_mask.copy()
    semantic_head_skin = empty_mask.copy()
    semantic_body_skin = empty_mask.copy()
    semantic_others = empty_mask.copy()

    if has_multiclass:
        semantic_head_skin = np.where(
            (multiclass_map == MP_CLASS_HAIR) | (multiclass_map == MP_CLASS_FACE_SKIN),
            255,
            0,
        ).astype(np.uint8)
        if has_pose:
            # Never allow stray background faces or hair misclassifications to invade the user's chest/torso
            head_max_y = int(min(h, round(shoulder_mid[1] + 0.25 * shoulder_width)))
            semantic_head_skin[head_max_y:, :] = 0
        if np.any(headwear_mask):
            semantic_head_skin = cv2.bitwise_or(semantic_head_skin, headwear_mask)
        semantic_body_skin = np.where(
            multiclass_map == MP_CLASS_BODY_SKIN, 255, 0
        ).astype(np.uint8)
        semantic_clothes_mask = np.where(
            (multiclass_map == MP_CLASS_CLOTHES) & (headwear_mask == 0), 255, 0
        ).astype(np.uint8)
        raw_others = np.where(multiclass_map == MP_CLASS_OTHERS, 255, 0).astype(np.uint8)
        # Protect large non-clothing accessories (shoes, sandals, glasses, bags, trophies)
        # while ignoring tiny interior garment logos/prints
        semantic_others = _filter_large_components(
            raw_others, min_area=config.max_interior_other_hole_px
        )
        skin_mask = cv2.bitwise_or(semantic_head_skin, semantic_body_skin)
    else:
        skin_mask = detect_skin_mask(rgb_image, config=config)

    skin_mask = cv2.bitwise_and(skin_mask, person_bin)

    # 1. Head and neck protection mask + real head height measurement
    if has_multiclass and np.any(semantic_head_skin):
        neck_skin = np.zeros((h, w), dtype=np.uint8)
        neck_y_limit = int(min(h, round(shoulder_mid[1] + 0.25 * body_scale)))
        neck_skin[:neck_y_limit, :] = semantic_body_skin[:neck_y_limit, :]
        head_mask = cv2.bitwise_or(semantic_head_skin, neck_skin)
    else:
        head_mask = np.zeros((h, w), dtype=np.uint8)
        nose = kp.get(
            "nose",
            (shoulder_mid[0], max(0.0, shoulder_mid[1] - 0.55 * shoulder_width)),
        )
        head_cx = float(nose[0])
        head_half_w = max(14.0, 0.40 * shoulder_width)
        neck_y = int(round(shoulder_mid[1] - 0.02 * shoulder_width))
        x1 = max(0, int(round(head_cx - head_half_w)))
        x2 = min(w, int(round(head_cx + head_half_w)))
        head_mask[: max(0, min(h, neck_y)), x1:x2] = 255

    head_mask = cv2.bitwise_and(head_mask, person_bin)
    # Measure head height strictly from hair+face (excluding low V-neck chest skin)
    if has_multiclass and np.any(semantic_head_skin):
        head_ys = np.where(cv2.bitwise_and(semantic_head_skin, person_bin) > 0)[0]
    else:
        head_ys = np.where(head_mask > 0)[0]
    head_height_px = (
        float(head_ys.max() - head_ys.min())
        if len(head_ys) > 10
        else 0.16 * person_h
    )

    # 2. Forearms & hands mask (adaptive to subject size / age / weight)
    arms_mask = np.zeros((h, w), dtype=np.uint8)
    forearm_thickness = max(5, int(round(config.forearm_thickness_ratio * body_scale)))
    hand_radius = max(7, int(round(config.hand_radius_ratio * body_scale)))
    for side in ("left", "right"):
        elbow = kp.get(f"{side}_elbow")
        wrist = kp.get(f"{side}_wrist")
        if elbow is not None and wrist is not None:
            cv2.line(
                arms_mask,
                _pt_int(elbow),
                _pt_int(wrist),
                255,
                thickness=forearm_thickness * 2,
            )
        if wrist is not None:
            cv2.circle(arms_mask, _pt_int(wrist), hand_radius, 255, thickness=-1)
    arms_mask = cv2.bitwise_and(arms_mask, person_bin)

    # Strict non-clothing protection: head/hair/neck + exposed body skin + shoes/accessories
    if has_multiclass:
        preserve_mask = cv2.bitwise_or(head_mask, semantic_body_skin)
        preserve_mask = cv2.bitwise_or(preserve_mask, semantic_others)
    else:
        arms_skin = cv2.bitwise_and(arms_mask, skin_mask)
        preserve_mask = cv2.bitwise_or(head_mask, arms_skin)
        # Protect exposed lower legs/ankles below knee level in non-multiclass fallback
        if person_h / max(head_height_px, 16.0) >= 4.2:
            lower_leg_zone = np.zeros((h, w), dtype=np.uint8)
            lower_leg_zone[int(round(person_y_min + 0.65 * person_h)) :, :] = 255
            preserve_mask = cv2.bitwise_or(
                preserve_mask, cv2.bitwise_and(skin_mask, lower_leg_zone)
            )

    if has_pose:
        for side in ("left", "right"):
            wrist = kp.get(f"{side}_wrist")
            elbow = kp.get(f"{side}_elbow")
            if wrist is not None:
                hx, hy = float(wrist[0]), float(wrist[1])
                if elbow is not None:
                    vx, vy = hx - float(elbow[0]), hy - float(elbow[1])
                    vlen = max(1e-3, float(np.hypot(vx, vy)))
                    # Offset protection slightly past the wrist joint onto the palm/fingers, not sleeve cuffs
                    hx += (vx / vlen) * (0.45 * hand_radius)
                    hy += (vy / vlen) * (0.45 * hand_radius)
                cv2.circle(
                    preserve_mask,
                    _pt_int((hx, hy)),
                    max(4, int(round(hand_radius * 0.72))),
                    255,
                    thickness=-1,
                )
    preserve_mask = cv2.bitwise_and(preserve_mask, person_bin)

    # 3. Adaptive torso polygon (respects wide/heavy waist/hips as well as slim children)
    torso_pad_x = config.torso_width_pad_ratio * body_scale
    torso_pad_y = config.torso_bottom_pad_ratio * shoulder_width

    upper_x_left = min(ls[0], rs[0]) - torso_pad_x
    upper_x_right = max(ls[0], rs[0]) + torso_pad_x
    lower_x_left = min(lh[0], rh[0], h_x0 if hip_sil_w > 0 else lh[0]) - 0.10 * body_scale
    lower_x_right = max(lh[0], rh[0], h_x1 if hip_sil_w > 0 else rh[0]) + 0.10 * body_scale
    if torso_sil_w > 0:
        upper_x_left = min(upper_x_left, t_x0 - 4.0)
        upper_x_right = max(upper_x_right, t_x1 + 4.0)

    top_left = (upper_x_left, min(ls[1], rs[1]) - 0.12 * shoulder_width)
    top_right = (upper_x_right, min(ls[1], rs[1]) - 0.12 * shoulder_width)
    bot_right = (lower_x_right, max(lh[1], rh[1]) + torso_pad_y)
    bot_left = (lower_x_left, max(lh[1], rh[1]) + torso_pad_y)

    torso_poly = np.array(
        [_pt_int(p) for p in (top_left, top_right, bot_right, bot_left)],
        dtype=np.int32,
    )
    torso_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(torso_mask, [torso_poly], 255)
    torso_mask = cv2.bitwise_and(torso_mask, person_bin)
    torso_mask = cv2.bitwise_and(torso_mask, cv2.bitwise_not(preserve_mask))

    # 4. Lower-body region mask (from waist/hips down to ankles, excluding shoes & skin)
    lower_region_mask = np.zeros((h, w), dtype=np.uint8)
    lower_start_y = max(0, int(round(hip_y - 0.05 * person_h)))
    lower_region_mask[lower_start_y:, :] = person_bin[lower_start_y:, :]
    lower_region_mask = cv2.bitwise_and(lower_region_mask, cv2.bitwise_not(preserve_mask))

    # 5. Semantic body_parse_map
    body_parse_map = np.zeros((h, w), dtype=np.uint8)
    body_parse_map[person_bin > 0] = LABEL_LOWER_BODY
    body_parse_map[torso_mask > 0] = LABEL_TORSO
    body_parse_map[arms_mask > 0] = LABEL_ARMS_HANDS
    body_parse_map[head_mask > 0] = LABEL_HEAD_NECK

    return {
        "body_parse_map": body_parse_map,
        "head_mask": head_mask,
        "torso_mask": torso_mask,
        "lower_region_mask": lower_region_mask,
        "arms_mask": arms_mask,
        "preserve_mask": preserve_mask,
        "skin_mask": skin_mask,
        "semantic_clothes_mask": cv2.bitwise_and(semantic_clothes_mask, person_bin),
        "upper_body_limit_y": np.array([upper_body_limit_y], dtype=np.int32),
        "head_height_px": head_height_px,
        "person_height_px": person_h,
        "body_profile": {
            "shoulder_width_px": round(shoulder_width, 1),
            "torso_width_px": round(effective_torso_w, 1),
            "hip_width_px": round(hip_sil_w, 1),
            "body_scale_px": round(body_scale, 1),
            "body_scale_category": build_category,
        },
    }
