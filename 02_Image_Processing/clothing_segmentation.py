"""Upper-body clothing segmentation isolated from person_mask and body_parsing output."""

from __future__ import annotations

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


def segment_clothing(
    rgb_image: np.ndarray,
    person_mask: np.ndarray,
    keypoints_dict: dict[str, tuple[float, float]] | None = None,
    multiclass_map: np.ndarray | None = None,
    parsed_parts: dict[str, np.ndarray] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
) -> dict[str, np.ndarray]:
    """Isolate the upper-body garment while preserving head, neck, and hands."""
    rgb_image = validate_rgb_image(rgb_image)
    person_bin = (person_mask >= 128).astype(np.uint8) * 255

    parts = parsed_parts or parse_body_parts(
        rgb_image,
        person_bin,
        keypoints_dict=keypoints_dict,
        multiclass_map=multiclass_map,
        config=config,
    )
    torso_mask = parts["torso_mask"]
    preserve_mask = parts["preserve_mask"]
    semantic_clothes = parts.get("semantic_clothes_mask", np.zeros_like(person_bin))
    limit_arr = parts.get("upper_body_limit_y")
    upper_limit_y = int(limit_arr[0]) if limit_arr is not None else person_bin.shape[0] - 1

    if not np.any(torso_mask) and not np.any(semantic_clothes):
        return {
            "clothing_mask": np.zeros_like(person_bin),
            "preserve_mask": preserve_mask,
            "body_parse_map": parts["body_parse_map"],
        }

    # Prefer MediaPipe semantic clothes constrained to upper-body region when available
    if np.any(semantic_clothes):
        upper_crop = np.zeros_like(person_bin)
        upper_crop[: upper_limit_y + 1, :] = 255
        semantic_upper = cv2.bitwise_and(semantic_clothes, upper_crop)
        # Union with torso_mask inside semantic_clothes or core chest to keep patterned shirts whole
        clothing_mask = cv2.bitwise_or(semantic_upper, cv2.bitwise_and(torso_mask, semantic_clothes))
        if np.count_nonzero(clothing_mask) < 100:
            clothing_mask = cv2.bitwise_or(torso_mask, semantic_upper)
    else:
        upper_zone = cv2.bitwise_or(torso_mask, parts["arms_mask"])
        core_pixels = torso_mask > 0
        if np.count_nonzero(core_pixels) >= 50:
            lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32)
            median_color = np.median(lab[core_pixels], axis=0)
            color_dist = np.linalg.norm(lab - median_color, axis=2)
            dist_thresh = max(45.0, float(np.percentile(color_dist[core_pixels], 90)) * 1.45)
            color_match = (color_dist <= dist_thresh).astype(np.uint8) * 255
            refined_sleeves = cv2.bitwise_and(parts["arms_mask"], color_match)
            clothing_mask = cv2.bitwise_or(torso_mask, refined_sleeves)
        else:
            clothing_mask = upper_zone
        clothing_mask = cv2.bitwise_and(clothing_mask, cv2.bitwise_not(parts["skin_mask"]))

    clothing_mask = cv2.bitwise_and(clothing_mask, person_bin)
    clothing_mask = cv2.bitwise_and(clothing_mask, cv2.bitwise_not(preserve_mask))

    return {
        "clothing_mask": clothing_mask,
        "preserve_mask": preserve_mask,
        "body_parse_map": parts["body_parse_map"],
    }
