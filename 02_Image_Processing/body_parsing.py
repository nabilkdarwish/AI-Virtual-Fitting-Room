"""Body part parsing (head/neck, torso, arms/hands) to protect skin and face during try-on."""

from __future__ import annotations

import cv2
import numpy as np

try:
    from .human_segmentation import (
        MP_CLASS_BODY_SKIN,
        MP_CLASS_CLOTHES,
        MP_CLASS_FACE_SKIN,
        MP_CLASS_HAIR,
    )
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from .preprocessing import validate_rgb_image
except ImportError:
    from human_segmentation import (
        MP_CLASS_BODY_SKIN,
        MP_CLASS_CLOTHES,
        MP_CLASS_FACE_SKIN,
        MP_CLASS_HAIR,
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


def _infer_fallback_keypoints(
    person_mask: np.ndarray,
    multiclass_map: np.ndarray | None = None,
) -> dict[str, tuple[float, float]]:
    """Estimate upper-body landmarks from multiclass cues or silhouette geometry when Pose is absent."""
    ys, xs = np.where(person_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return {}

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)
    cx = (x_min + x_max) / 2.0

    # Find shoulder height from semantic clothes top if available, else neck-to-shoulder widening
    shoulder_y = y_min + 0.19 * h
    if multiclass_map is not None:
        cloth_ys, cloth_xs = np.where(multiclass_map == MP_CLASS_CLOTHES)
        if len(cloth_ys) > 20:
            shoulder_y = float(np.percentile(cloth_ys, 3)) + 0.03 * h
            cx = float(np.median(cloth_xs))
    else:
        # Scan upper portion for neck constriction then widening into shoulders
        y_start = int(round(y_min + 0.08 * h))
        y_end = int(round(y_min + 0.25 * h))
        row_widths = [int(np.count_nonzero(person_mask[y])) for y in range(y_start, max(y_start + 1, y_end))]
        if row_widths:
            neck_idx = int(np.argmin(row_widths))
            shoulder_y = float(min(y_end, y_start + neck_idx + max(4, int(0.04 * h))))

    # Aspect ratio tells us whether frame is full-body (~tall) vs close-up upper-body
    aspect = h / w
    hip_y = y_min + (0.52 * h if aspect > 1.8 else 0.78 * h)
    elbow_y = shoulder_y + 0.48 * (hip_y - shoulder_y)
    wrist_y = shoulder_y + 0.85 * (hip_y - shoulder_y)

    shoulder_row = int(np.clip(round(shoulder_y), 0, person_mask.shape[0] - 1))
    s_xs = np.where(person_mask[shoulder_row] > 0)[0]
    if len(s_xs) > 10:
        half_s = max(18.0, 0.32 * float(s_xs.max() - s_xs.min()))
        cx_s = float((s_xs.min() + s_xs.max()) / 2.0)
    else:
        half_s = 0.22 * w
        cx_s = cx

    return {
        "nose": (cx_s, y_min + 0.10 * h),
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


def parse_body_parts(
    rgb_image: np.ndarray,
    person_mask: np.ndarray,
    keypoints_dict: dict[str, tuple[float, float]] | None = None,
    multiclass_map: np.ndarray | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
) -> dict[str, np.ndarray]:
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
            "arms_mask": empty_mask.copy(),
            "preserve_mask": empty_mask.copy(),
            "skin_mask": empty_mask.copy(),
            "semantic_clothes_mask": empty_mask.copy(),
            "upper_body_limit_y": np.array([h], dtype=np.int32),
        }

    has_pose = bool(keypoints_dict and "left_shoulder" in keypoints_dict and "right_shoulder" in keypoints_dict)
    fallback_kp = _infer_fallback_keypoints(person_bin, multiclass_map=multiclass_map)
    kp = {**fallback_kp, **(keypoints_dict or {})}

    ls = kp["left_shoulder"]
    rs = kp["right_shoulder"]
    shoulder_width = max(20.0, float(np.hypot(ls[0] - rs[0], ls[1] - rs[1])))
    shoulder_mid = ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)

    lh = kp.get("left_hip", (ls[0], min(h - 1.0, ls[1] + 1.45 * shoulder_width)))
    rh = kp.get("right_hip", (rs[0], min(h - 1.0, rs[1] + 1.45 * shoulder_width)))
    upper_body_limit_y = int(min(h - 1, round(max(lh[1], rh[1]) + config.torso_bottom_pad_ratio * shoulder_width)))

    # Semantic cues from MediaPipe Multiclass when available
    has_multiclass = multiclass_map is not None and multiclass_map.shape == (h, w)
    semantic_clothes_mask = empty_mask.copy()
    semantic_head_skin = empty_mask.copy()
    semantic_body_skin = empty_mask.copy()

    if has_multiclass:
        semantic_head_skin = np.where(
            (multiclass_map == MP_CLASS_HAIR) | (multiclass_map == MP_CLASS_FACE_SKIN),
            255,
            0,
        ).astype(np.uint8)
        semantic_body_skin = np.where(multiclass_map == MP_CLASS_BODY_SKIN, 255, 0).astype(np.uint8)
        semantic_clothes_mask = np.where(multiclass_map == MP_CLASS_CLOTHES, 255, 0).astype(np.uint8)
        skin_mask = cv2.bitwise_or(semantic_head_skin, semantic_body_skin)
    else:
        skin_mask = detect_skin_mask(rgb_image, config=config)

    skin_mask = cv2.bitwise_and(skin_mask, person_bin)

    # 1. Head and neck protection mask (never spans full image width over shoulders)
    if has_multiclass and np.any(semantic_head_skin):
        neck_skin = np.zeros((h, w), dtype=np.uint8)
        neck_y_limit = int(min(h, round(shoulder_mid[1] + 0.25 * shoulder_width)))
        neck_skin[:neck_y_limit, :] = semantic_body_skin[:neck_y_limit, :]
        head_mask = cv2.bitwise_or(semantic_head_skin, neck_skin)
    else:
        head_mask = np.zeros((h, w), dtype=np.uint8)
        nose = kp.get("nose", (shoulder_mid[0], max(0.0, shoulder_mid[1] - 0.55 * shoulder_width)))
        head_cx = float(nose[0])
        head_half_w = max(14.0, 0.42 * shoulder_width)
        neck_y = int(round(shoulder_mid[1] + 0.04 * shoulder_width))
        x1 = max(0, int(round(head_cx - head_half_w)))
        x2 = min(w, int(round(head_cx + head_half_w)))
        head_mask[: max(0, min(h, neck_y)), x1:x2] = 255

    head_mask = cv2.bitwise_and(head_mask, person_bin)

    # 2. Forearms & hands mask (when real Pose exists, only use actually detected elbows/wrists
    #    so close-up webcams never inject synthetic fallback hands onto the chest)
    arms_mask = np.zeros((h, w), dtype=np.uint8)
    forearm_thickness = max(6, int(round(config.forearm_thickness_ratio * shoulder_width)))
    hand_radius = max(8, int(round(config.hand_radius_ratio * shoulder_width)))
    arm_kp = (keypoints_dict or {}) if has_pose else kp
    for side in ("left", "right"):
        elbow = arm_kp.get(f"{side}_elbow")
        wrist = arm_kp.get(f"{side}_wrist")
        if elbow is not None and wrist is not None:
            cv2.line(arms_mask, _pt_int(elbow), _pt_int(wrist), 255, thickness=forearm_thickness * 2)
        if wrist is not None:
            cv2.circle(arms_mask, _pt_int(wrist), hand_radius, 255, thickness=-1)
    arms_mask = cv2.bitwise_and(arms_mask, person_bin)

    # Protect exposed skin (head/hair/neck + body skin such as arms/hands/legs + explicit wrist hands when Pose exists)
    if has_multiclass:
        preserve_mask = cv2.bitwise_or(head_mask, semantic_body_skin)
    else:
        arms_skin = cv2.bitwise_and(arms_mask, skin_mask)
        preserve_mask = cv2.bitwise_or(head_mask, arms_skin)

    if has_pose and keypoints_dict:
        for side in ("left", "right"):
            wrist = keypoints_dict.get(f"{side}_wrist")
            if wrist is not None:
                cv2.circle(preserve_mask, _pt_int(wrist), int(round(hand_radius * 0.85)), 255, thickness=-1)
    preserve_mask = cv2.bitwise_and(preserve_mask, person_bin)

    # 3. Torso / upper-garment candidate region
    torso_pad_x = config.torso_width_pad_ratio * shoulder_width
    torso_pad_y = config.torso_bottom_pad_ratio * shoulder_width

    top_left = (min(ls[0], rs[0]) - torso_pad_x, min(ls[1], rs[1]) - 0.12 * shoulder_width)
    top_right = (max(ls[0], rs[0]) + torso_pad_x, min(ls[1], rs[1]) - 0.12 * shoulder_width)
    bot_right = (max(lh[0], rh[0]) + torso_pad_x, max(lh[1], rh[1]) + torso_pad_y)
    bot_left = (min(lh[0], rh[0]) - torso_pad_x, max(lh[1], rh[1]) + torso_pad_y)

    torso_poly = np.array([_pt_int(p) for p in (top_left, top_right, bot_right, bot_left)], dtype=np.int32)
    torso_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(torso_mask, [torso_poly], 255)
    torso_mask = cv2.bitwise_and(torso_mask, person_bin)
    torso_mask = cv2.bitwise_and(torso_mask, cv2.bitwise_not(preserve_mask))

    # 4. Semantic body_parse_map
    body_parse_map = np.zeros((h, w), dtype=np.uint8)
    body_parse_map[person_bin > 0] = LABEL_LOWER_BODY
    body_parse_map[torso_mask > 0] = LABEL_TORSO
    body_parse_map[arms_mask > 0] = LABEL_ARMS_HANDS
    body_parse_map[head_mask > 0] = LABEL_HEAD_NECK

    return {
        "body_parse_map": body_parse_map,
        "head_mask": head_mask,
        "torso_mask": torso_mask,
        "arms_mask": arms_mask,
        "preserve_mask": preserve_mask,
        "skin_mask": skin_mask,
        "semantic_clothes_mask": cv2.bitwise_and(semantic_clothes_mask, person_bin),
        "upper_body_limit_y": np.array([upper_body_limit_y], dtype=np.int32),
    }
