"""Multi-part clothing segmentation (upper, lower, and one-piece full garment) with skin isolation."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

try:
    from .body_parsing import parse_body_parts
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from .preprocessing import validate_rgb_image
except ImportError:
    from body_parsing import parse_body_parts
    from image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from preprocessing import validate_rgb_image


def _fill_small_interior_holes(mask: np.ndarray, max_hole_area: int = 900) -> np.ndarray:
    """Fill small interior logo/print cutouts without closing leg or arm gaps."""
    if not np.any(mask):
        return mask
    h, w = mask.shape[:2]
    inv = cv2.bitwise_not(mask)
    num_holes, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    out = mask.copy()
    for idx in range(1, num_holes):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        x, y, bw, bh, _ = stats[idx]
        touches_border = x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h
        if not touches_border and area < max_hole_area:
            out[labels == idx] = 255
    return out


def _detect_trouser_leg_bifurcation(clothes_mask: np.ndarray, y_min: int, y_max: int) -> bool:
    """Check whether the lower half of clothes_mask splits into two separated pant legs."""
    cloth_h = y_max - y_min
    if cloth_h < 80:
        return False

    scan_y0 = y_min + int(0.62 * cloth_h)
    scan_y1 = y_min + int(0.90 * cloth_h)
    split_rows = 0
    total_rows = 0
    for y in range(scan_y0, scan_y1, 2):
        row = clothes_mask[y] > 0
        xs = np.where(row)[0]
        if len(xs) < 12:
            continue
        total_rows += 1
        span = row[xs.min() : xs.max() + 1]
        # Background gap inside the horizontal span of the lower garment
        bg_gaps = np.where(~span)[0]
        if len(bg_gaps) >= max(4, int(0.08 * len(span))):
            split_rows += 1

    return total_rows >= 8 and (split_rows / total_rows) >= 0.45


def _analyze_garment_structure(
    rgb_image: np.ndarray,
    clothes_mask: np.ndarray,
    person_mask: np.ndarray,
    head_height_px: float,
    person_height_px: float,
    waist_hint_y: int,
    keypoints_dict: dict[str, Any] | None,
    config: ImageProcessingConfig,
) -> tuple[str, int | None]:
    """Classify outfit as 'one_piece', 'two_piece', or 'upper_only' and locate waist split."""
    if not np.any(clothes_mask):
        return "none", None

    ys = np.where(clothes_mask > 0)[0]
    c_min, c_max = int(ys.min()), int(ys.max())
    cloth_h = max(1, c_max - c_min)

    # Determine whether lower garments are visible (using weight-invariant vertical head ratio)
    has_lower_pose = bool(
        keypoints_dict
        and any(k in keypoints_dict for k in ("left_knee", "right_knee", "left_ankle", "right_ankle"))
    )
    safe_head = max(head_height_px, 20.0)
    person_over_head = person_height_px / safe_head
    person_ys = np.where(person_mask > 0)[0]
    p_max = int(person_ys.max()) if len(person_ys) else c_max
    non_black_rows = np.where(np.any(rgb_image > 8, axis=(1, 2)))[0]
    content_bottom = int(non_black_rows.max()) if len(non_black_rows) else rgb_image.shape[0] - 1
    bottom_cropped = p_max >= (content_bottom - 6)

    has_lower_pixels = (
        np.count_nonzero(clothes_mask[min(clothes_mask.shape[0] - 1, waist_hint_y) :, :])
        >= max(120, int(0.004 * clothes_mask.shape[0] * clothes_mask.shape[1]))
    )
    has_hip_pose = bool(
        keypoints_dict and ("left_hip" in keypoints_dict or "right_hip" in keypoints_dict)
    )
    # On half-body laptop shots where hips AND upper thighs/pants are visible below waist_hint_y,
    # treat as two-region so upper_clothing_mask terminates cleanly at the true shirt hem (belt line).
    min_lower_reach = max(8, int(0.035 * clothes_mask.shape[0]))
    half_body_with_pants = has_hip_pose and has_lower_pixels and (c_max >= waist_hint_y + min_lower_reach)
    lower_visible = has_lower_pose or half_body_with_pants or (
        has_lower_pixels
        and (
            person_over_head >= 4.05
            or (not bottom_cropped and person_over_head >= 3.2)
        )
    )
    if not lower_visible:
        return "upper_only", None

    # Allow explicit override from catalog / UI when requested
    mode = config.garment_mode.lower()
    if mode == "one_piece":
        return "one_piece", None

    # Compute LAB color transition & horizontal edge seam strength along the waist search band
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    u_mask = np.zeros_like(clothes_mask, dtype=bool)
    l_mask = np.zeros_like(clothes_mask, dtype=bool)
    u_mask[c_min + int(0.15 * cloth_h) : c_min + int(0.42 * cloth_h), :] = True
    l_mask[c_min + int(0.58 * cloth_h) : c_min + int(0.88 * cloth_h), :] = True
    u_pix = lab[(clothes_mask > 0) & u_mask]
    l_pix = lab[(clothes_mask > 0) & l_mask]

    dist_ul = (
        float(np.linalg.norm(np.median(u_pix, axis=0) - np.median(l_pix, axis=0)))
        if len(u_pix) >= 30 and len(l_pix) >= 30
        else 0.0
    )

    search_y0 = c_min + int(0.28 * cloth_h)
    search_y1 = c_min + int(0.68 * cloth_h)
    if has_hip_pose:
        # Anchor waist split around Youssef's real hip landmarks while allowing untucked/longer
        # shirt hems below hip_y on half-body webcam framing so trousers never climb onto shirts.
        search_y0 = max(c_min + int(0.32 * cloth_h), waist_hint_y - int(0.05 * cloth_h))
        search_y1 = min(c_max - 4, waist_hint_y + int(0.30 * cloth_h))
        if search_y1 <= search_y0:
            search_y0 = max(c_min + int(0.28 * cloth_h), min(waist_hint_y - 6, c_max - 12))
            search_y1 = min(c_max - 2, max(search_y0 + 4, waist_hint_y + 16))

    best_y = int(np.clip(waist_hint_y, search_y0, max(search_y0 + 1, search_y1)))
    best_score = -1.0

    # O(H) prefix-sum vectorization (~0.5 ms vs ~128 ms for per-row boolean median loops)
    h_img = clothes_mask.shape[0]
    mask_f = (clothes_mask > 0).astype(np.float32)
    row_cnt = mask_f.sum(axis=1)
    row_lab = (lab * mask_f[:, :, None]).sum(axis=1)
    row_gy = (gy * mask_f).sum(axis=1)

    cs_cnt = np.concatenate([[0.0], np.cumsum(row_cnt)])
    cs_lab = np.vstack([np.zeros((1, 3), dtype=np.float32), np.cumsum(row_lab, axis=0)])
    cs_gy = np.concatenate([[0.0], np.cumsum(row_gy)])

    for y in range(search_y0, max(search_y0 + 1, search_y1), 2):
        t0, t1 = max(0, y - 24), y
        b0, b1 = min(h_img, y + 1), min(h_img, y + 25)
        top_cnt = float(cs_cnt[t1] - cs_cnt[t0])
        bot_cnt = float(cs_cnt[b1] - cs_cnt[b0])
        if top_cnt < 30.0 or bot_cnt < 30.0:
            continue
        top_mean = (cs_lab[t1] - cs_lab[t0]) / top_cnt
        bot_mean = (cs_lab[b1] - cs_lab[b0]) / bot_cnt
        cd = float(np.linalg.norm(top_mean - bot_mean))

        e0, e1 = max(0, y - 1), min(h_img, y + 2)
        e_cnt = float(cs_cnt[e1] - cs_cnt[e0])
        row_edge = float((cs_gy[e1] - cs_gy[e0]) / e_cnt) if e_cnt > 0.0 else 0.0

        # Slight anatomical preference toward pose hip hem so hoodie pockets don't hijack the waist split
        pose_bonus = (
            6.0 * float(np.exp(-0.5 * ((y - waist_hint_y) / max(12.0, 0.08 * cloth_h)) ** 2))
            if has_hip_pose
            else 0.0
        )
        score = cd + 0.35 * row_edge + pose_bonus
        if score > best_score:
            best_score = score
            best_y = y

    has_two_legs = _detect_trouser_leg_bifurcation(clothes_mask, c_min, c_max)
    if mode == "two_piece":
        return "two_piece", best_y

    is_one_piece = (
        dist_ul < config.one_piece_color_dist_threshold
        and best_score < config.one_piece_seam_score_threshold
        and not has_two_legs
    )
    if is_one_piece:
        return "one_piece", None
    return "two_piece", best_y


def _refine_two_piece_boundary(
    rgb_image: np.ndarray,
    all_clothes: np.ndarray,
    waist_split_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split two-piece outfits while keeping long coat/jacket flaps with the upper mask."""
    upper_mask = all_clothes.copy()
    upper_mask[waist_split_y:, :] = 0
    lower_mask = all_clothes.copy()
    lower_mask[:waist_split_y, :] = 0

    ys_low = np.where(lower_mask > 0)[0]
    if len(ys_low) < 100 or not np.any(upper_mask):
        return upper_mask, lower_mask

    c_max = int(ys_low.max())
    lower_h = max(1, c_max - waist_split_y)
    if lower_h < 40:
        return upper_mask, lower_mask

    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32)

    # 1. Sample pure lower-garment core (knees-to-ankles zone, below coat/jacket hems)
    lower_core_mask = np.zeros_like(lower_mask, dtype=bool)
    lower_core_mask[waist_split_y + int(0.48 * lower_h) :, :] = True
    lower_core_pix = lab[(lower_mask > 0) & lower_core_mask]
    if len(lower_core_pix) < 60:
        lower_core_pix = lab[lower_mask > 0]
    lower_median = np.median(lower_core_pix, axis=0)

    # 2. Extract distinct upper garment color clusters just above the waist (coat vs inner shirt)
    band_y0 = max(0, waist_split_y - 95)
    upper_band = np.zeros_like(upper_mask, dtype=bool)
    upper_band[band_y0:waist_split_y, :] = upper_mask[band_y0:waist_split_y, :] > 0
    upper_pix = lab[upper_band]
    if len(upper_pix) < 60:
        return upper_mask, lower_mask

    if len(upper_pix) > 900:
        step = max(1, len(upper_pix) // 900)
        upper_sample = upper_pix[::step]
    else:
        upper_sample = upper_pix

    k = min(3, max(1, len(upper_sample) // 30))
    if k > 1:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, centers = cv2.kmeans(
            upper_sample.astype(np.float32),
            k,
            None,
            criteria,
            1,
            cv2.KMEANS_PP_CENTERS,
        )
    else:
        centers = np.median(upper_sample, axis=0, keepdims=True)

    # Keep only upper clusters that are clearly distinct from the lower garment
    coat_centers = [
        c for c in centers if float(np.linalg.norm(c - lower_median)) >= 22.0
    ]
    if not coat_centers:
        return upper_mask, lower_mask

    # 3. Identify lower-zone pixels matching a coat cluster much better than the lower garment
    # Weight L slightly lower (0.65) so shaded/lit folds of the same coat stay matched by chroma
    lower_bool = lower_mask > 0
    lab_w = lab * np.array([0.65, 1.0, 1.0], dtype=np.float32)
    lower_med_w = lower_median * np.array([0.65, 1.0, 1.0], dtype=np.float32)
    d_lower = np.linalg.norm(lab_w - lower_med_w, axis=2)
    d_coat = np.min(
        np.stack(
            [np.linalg.norm(lab_w - (c * np.array([0.65, 1.0, 1.0], dtype=np.float32)), axis=2) for c in coat_centers],
            axis=0,
        ),
        axis=0,
    )
    coat_candidates = (
        lower_bool & (d_coat < 36.0) & ((d_coat + 12.0) < d_lower)
    ).astype(np.uint8) * 255
    # Restrict coat flaps above ankle/hem end (~88% of lower span)
    ankle_cut = waist_split_y + int(0.88 * lower_h)
    coat_candidates[ankle_cut:, :] = 0

    if np.count_nonzero(coat_candidates) < 150:
        return upper_mask, lower_mask

    # 4. Verify spatial continuity from above waist_split_y (allowing hand-in-pocket vertical gaps)
    seed_band = np.zeros_like(upper_mask)
    seed_y0 = max(0, waist_split_y - 24)
    upper_seed_bool = (upper_mask > 0) & (d_coat < 36.0) & ((d_coat + 10.0) < d_lower)
    seed_band[seed_y0:waist_split_y, :] = np.where(
        upper_seed_bool[seed_y0:waist_split_y, :], 255, 0
    ).astype(np.uint8)
    if not np.any(seed_band):
        return upper_mask, lower_mask

    combined = cv2.bitwise_or(seed_band, coat_candidates)
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bridged = cv2.dilate(combined, bridge_kernel, iterations=1)
    num_labels, labels = cv2.connectedComponents(bridged, connectivity=8)

    seed_labels = set(np.unique(labels[seed_band > 0])) - {0}
    flap_mask = np.zeros_like(lower_mask)
    for lbl in range(1, num_labels):
        comp_cand = (labels == lbl) & (coat_candidates > 0)
        area = int(np.count_nonzero(comp_cand))
        if area < 150:
            continue
        if lbl in seed_labels:
            flap_mask[comp_cand] = 255
            continue
        # Handle coat tails separated from upper coat by a hand/wrist in a pocket
        c_ys, c_xs = np.where(comp_cand)
        if int(c_ys.min()) <= waist_split_y + int(0.28 * lower_h):
            x0 = max(0, int(c_xs.min()) - 12)
            x1 = min(upper_mask.shape[1], int(c_xs.max()) + 12)
            if np.any(seed_band[:, x0:x1]) and float(np.median(d_lower[comp_cand])) >= 35.0:
                flap_mask[comp_cand] = 255

    if np.any(flap_mask):
        # Absorb directly connected shaded coat folds/linings that clearly differ from lower garment
        non_lower_near_flap = lower_bool & (d_lower >= 34.0)
        non_lower_near_flap[ankle_cut:, :] = False
        near_zone = cv2.dilate(
            flap_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)), iterations=1
        )
        extra_fold = np.where(non_lower_near_flap & (near_zone > 0), 255, 0).astype(np.uint8)
        flap_mask = cv2.bitwise_or(flap_mask, extra_fold)
        # Fill small bright/fold holes inside coat flaps without leaving lower_mask bounds
        flap_mask = cv2.bitwise_and(
            _fill_small_interior_holes(flap_mask, max_hole_area=600),
            lower_mask,
        )
        upper_mask = cv2.bitwise_or(upper_mask, flap_mask)
        lower_mask = cv2.bitwise_and(lower_mask, cv2.bitwise_not(flap_mask))

    return upper_mask, lower_mask


def detect_clothing_region(
    rgb_image: np.ndarray,
    person_mask: np.ndarray,
    keypoints_dict: dict[str, Any] | None = None,
    multiclass_map: np.ndarray | None = None,
    parsed_parts: dict[str, Any] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    target_part: str = "auto",
) -> dict[str, Any]:
    """Detect current clothing regions (upper, lower, full) while protecting skin and headwear."""
    rgb_image = validate_rgb_image(rgb_image)
    person_bin = (person_mask >= 128).astype(np.uint8) * 255
    empty = np.zeros_like(person_bin)

    parts = parsed_parts or parse_body_parts(
        rgb_image,
        person_bin,
        keypoints_dict=keypoints_dict,
        multiclass_map=multiclass_map,
        config=config,
    )
    torso_mask = parts["torso_mask"]
    lower_region = parts["lower_region_mask"]
    preserve_mask = parts["preserve_mask"]
    semantic_clothes = parts.get("semantic_clothes_mask", empty)
    limit_arr = parts.get("upper_body_limit_y")
    waist_hint_y = int(limit_arr[0]) if limit_arr is not None else person_bin.shape[0] - 1
    head_height_px = float(parts.get("head_height_px", 60.0))
    person_height_px = float(parts.get("person_height_px", person_bin.shape[0]))

    if not np.any(torso_mask) and not np.any(semantic_clothes):
        return {
            "clothing_mask": empty.copy(),
            "upper_clothing_mask": empty.copy(),
            "lower_clothing_mask": empty.copy(),
            "full_clothing_mask": empty.copy(),
            "preserve_mask": preserve_mask,
            "body_parse_map": parts["body_parse_map"],
            "garment_structure": "none",
            "active_target": "none",
            "waist_split_y": None,
            "body_profile": parts.get("body_profile", {}),
        }

    # Build clean full-garment mask strictly excluding skin, face, hair, and shoes/accessories
    if np.any(semantic_clothes):
        all_clothes = _fill_small_interior_holes(
            semantic_clothes, max_hole_area=config.max_interior_other_hole_px
        )
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        all_clothes = cv2.morphologyEx(all_clothes, cv2.MORPH_CLOSE, close_k)
    else:
        # Non-multiclass fallback (binary/GrabCut mode)
        upper_zone = cv2.bitwise_or(torso_mask, parts["arms_mask"])
        core_pixels = torso_mask > 0
        if np.count_nonzero(core_pixels) >= 50:
            lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32)
            median_color = np.median(lab[core_pixels], axis=0)
            color_dist = np.linalg.norm(lab - median_color, axis=2)
            dist_thresh = max(45.0, float(np.percentile(color_dist[core_pixels], 90)) * 1.45)
            color_match = (color_dist <= dist_thresh).astype(np.uint8) * 255
            upper_clothes = cv2.bitwise_or(
                torso_mask, cv2.bitwise_and(parts["arms_mask"], color_match)
            )
        else:
            upper_clothes = upper_zone
        # Include lower garment region while excluding shoes at very bottom ~8% and skin
        h = person_bin.shape[0]
        lower_clothes = lower_region.copy()
        ys_p = np.where(person_bin > 0)[0]
        if len(ys_p):
            shoe_cut_y = int(ys_p.min() + 0.91 * (ys_p.max() - ys_p.min()))
            lower_clothes[min(h, shoe_cut_y) :, :] = 0
        all_clothes = cv2.bitwise_or(upper_clothes, lower_clothes)
        all_clothes = cv2.bitwise_and(all_clothes, cv2.bitwise_not(parts["skin_mask"]))

    all_clothes = cv2.bitwise_and(all_clothes, person_bin)
    all_clothes = cv2.bitwise_and(all_clothes, cv2.bitwise_not(preserve_mask))

    structure, waist_split_y = _analyze_garment_structure(
        rgb_image=rgb_image,
        clothes_mask=all_clothes,
        person_mask=person_bin,
        head_height_px=head_height_px,
        person_height_px=person_height_px,
        waist_hint_y=waist_hint_y,
        keypoints_dict=keypoints_dict,
        config=config,
    )

    if structure == "one_piece":
        # One-piece garment: apply mask to the entire garment
        upper_mask = all_clothes.copy()
        lower_mask = all_clothes.copy()
        full_mask = all_clothes.copy()
    elif structure == "two_piece" and waist_split_y is not None:
        # Two-piece outfit: separate upper and lower cleanly while keeping coat/jacket flaps in upper
        upper_mask, lower_mask = _refine_two_piece_boundary(
            rgb_image=rgb_image,
            all_clothes=all_clothes,
            waist_split_y=waist_split_y,
        )
        full_mask = empty.copy()
    elif structure == "upper_only":
        upper_mask = all_clothes.copy()
        lower_mask = empty.copy()
        full_mask = empty.copy()
    else:
        upper_mask = empty.copy()
        lower_mask = empty.copy()
        full_mask = empty.copy()

    # Select which mask is currently activated
    req_target = target_part.lower()
    if structure == "one_piece":
        active_mask = full_mask
        active_target = "full"
    elif structure == "upper_only":
        if req_target == "lower":
            active_mask = empty.copy()
            active_target = "lower"
        else:
            active_mask = upper_mask
            active_target = "upper"
    elif structure == "two_piece":
        # A selected dress/jumpsuit must replace both pieces of the outfit currently worn.
        # For top or bottom garments, keep the original slot-specific behavior.
        if req_target == "catalog_full":
            full_mask = all_clothes.copy()
            active_mask = full_mask
            active_target = "full"
        elif req_target == "lower":
            active_mask = lower_mask
            active_target = "lower"
        elif req_target == "upper":
            active_mask = upper_mask
            active_target = "upper"
        else:
            fallback = config.default_two_piece_target.lower()
            if fallback == "lower":
                active_mask = lower_mask
                active_target = "lower"
            else:
                active_mask = upper_mask
                active_target = "upper"
    else:
        active_mask = empty.copy()
        active_target = "none"

    return {
        "clothing_mask": active_mask,
        "upper_clothing_mask": upper_mask,
        "lower_clothing_mask": lower_mask,
        "full_clothing_mask": full_mask,
        "preserve_mask": preserve_mask,
        "body_parse_map": parts["body_parse_map"],
        "garment_structure": structure,
        "active_target": active_target,
        "waist_split_y": waist_split_y,
        "body_profile": parts.get("body_profile", {}),
    }


# Backward-compatible alias
segment_clothing = detect_clothing_region
