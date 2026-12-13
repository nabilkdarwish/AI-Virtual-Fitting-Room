"""Frame preprocessing: resizing with aspect-ratio padding, denoising, and lighting enhancement."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

try:
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
except ImportError:
    from image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig


def validate_rgb_image(image: np.ndarray) -> np.ndarray:
    """Validate that the input is a 3-channel uint8 RGB image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Expected image to be a numpy.ndarray.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {image.shape}.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def resize_with_padding(
    image: np.ndarray,
    target_size: tuple[int, int],
    padding_color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Resize an RGB image to (target_width, target_height) preserving aspect ratio via letterbox padding."""
    image = validate_rgb_image(image)
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"target_size dimensions must be positive, got {target_size}.")

    src_h, src_w = image.shape[:2]
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top

    canvas = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=padding_color,
    )
    transform_info: dict[str, int | float] = {
        "scale": float(scale),
        "pad_left": pad_left,
        "pad_top": pad_top,
        "resized_width": new_w,
        "resized_height": new_h,
        "src_width": src_w,
        "src_height": src_h,
    }
    return canvas, transform_info


def _extract_xy_from_landmark(
    coords: object,
    src_w: float,
    src_h: float,
    normalized: bool,
) -> tuple[float, float] | None:
    """Extract (x_px, y_px) from a tuple/list, 01_Computer_Vision LandmarkPoint, or dict."""
    if coords is None:
        return None

    # 1. Support 01_Computer_Vision LandmarkPoint objects (.pixel_x/.pixel_y or .x/.y)
    if hasattr(coords, "pixel_x") and hasattr(coords, "pixel_y"):
        if hasattr(coords, "visible") and not bool(getattr(coords, "visible")):
            return None
        if normalized and hasattr(coords, "x") and hasattr(coords, "y"):
            return float(coords.x) * src_w, float(coords.y) * src_h
        return float(coords.pixel_x), float(coords.pixel_y)

    # 2. Support serialized LandmarkPoint.to_dict() payloads
    if isinstance(coords, dict):
        if "visible" in coords and not bool(coords["visible"]):
            return None
        if not normalized and isinstance(coords.get("pixel"), dict):
            px = coords["pixel"]
            return float(px["x"]), float(px["y"])
        if isinstance(coords.get("normalized"), dict):
            nm = coords["normalized"]
            return float(nm["x"]) * src_w, float(nm["y"]) * src_h
        if "x" in coords and "y" in coords:
            x, y = float(coords["x"]), float(coords["y"])
            return (x * src_w, y * src_h) if normalized else (x, y)
        return None

    # 3. Standard (x, y) tuple or sequence
    try:
        x, y = float(coords[0]), float(coords[1])  # type: ignore[index]
    except (TypeError, IndexError, KeyError):
        return None
    if normalized:
        return x * src_w, y * src_h
    return x, y


def _iter_landmark_entries(
    keypoints_dict: Any,
) -> list[tuple[str, object]]:
    """Flatten flat dicts, 01_Computer_Vision handoff dicts (`landmarks_33`), or FrameResult objects."""
    if not keypoints_dict:
        return []

    # 1. Direct 01_Computer_Vision FrameResult object (.landmarks + .derived_anchors)
    if hasattr(keypoints_dict, "landmarks") and isinstance(
        getattr(keypoints_dict, "landmarks"), dict
    ):
        entries: list[tuple[str, object]] = list(keypoints_dict.landmarks.items())
        derived = getattr(keypoints_dict, "derived_anchors", None)
        if isinstance(derived, dict):
            entries.extend(derived.items())
        return entries

    if not isinstance(keypoints_dict, dict):
        return []

    entries = []
    # 2. Grouped sub-dicts from 01_Computer_Vision.to_handoff_tuple() (lowest priority fallback)
    group_map = (
        ("shoulders", {"left": "left_shoulder", "right": "right_shoulder", "center": "shoulder_center"}),
        ("hips", {"left": "left_hip", "right": "right_hip", "center": "hip_center"}),
        ("elbows", {"left": "left_elbow", "right": "right_elbow"}),
        ("wrists", {"left": "left_wrist", "right": "right_wrist"}),
    )
    for group_key, sub_map in group_map:
        group_val = keypoints_dict.get(group_key)
        if isinstance(group_val, dict):
            for sub_key, canonical_name in sub_map.items():
                if sub_key in group_val and group_val[sub_key] is not None:
                    entries.append((canonical_name, group_val[sub_key]))

    # 3. Full 33 landmarks + derived anchors from 01_Computer_Vision handoff dict
    landmarks_33 = keypoints_dict.get("landmarks_33")
    if isinstance(landmarks_33, dict):
        entries.extend(landmarks_33.items())

    derived_anchors = keypoints_dict.get("derived_anchors")
    if isinstance(derived_anchors, dict):
        entries.extend(derived_anchors.items())

    # 4. Top-level flat entries (standard tuples, LandmarkPoint, or LandmarkPoint.to_dict())
    skip_meta_keys = {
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
    for name, coords in keypoints_dict.items():
        if name in skip_meta_keys:
            continue
        entries.append((name, coords))

    return entries


def map_keypoints_to_resized(
    keypoints_dict: dict[str, object] | Any | None,
    transform_info: dict[str, int | float],
    normalized: bool = False,
) -> dict[str, tuple[float, float]]:
    """Project source keypoints (tuples, dicts, LandmarkPoint, or 01_CV handoff) into resized space."""
    if not keypoints_dict:
        return {}

    scale = float(transform_info["scale"])
    pad_left = float(transform_info["pad_left"])
    pad_top = float(transform_info["pad_top"])
    src_w = float(transform_info["src_width"])
    src_h = float(transform_info["src_height"])

    mapped: dict[str, tuple[float, float]] = {}
    for name, coords in _iter_landmark_entries(keypoints_dict):
        extracted = _extract_xy_from_landmark(coords, src_w, src_h, normalized)
        if extracted is None:
            continue
        x, y = extracted
        mapped[name] = (x * scale + pad_left, y * scale + pad_top)
    return mapped


def denoise_image(
    image: np.ndarray,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    method: str | None = None,
) -> np.ndarray:
    """Apply edge-preserving Bilateral filtering or Gaussian smoothing."""
    image = validate_rgb_image(image)
    active_method = (method or config.denoise_method).lower()

    if active_method == "none":
        return image.copy()
    if active_method == "gaussian":
        k = config.gaussian_kernel_size | 1
        return cv2.GaussianBlur(image, (k, k), sigmaX=0)
    if active_method == "bilateral":
        return cv2.bilateralFilter(
            image,
            d=config.bilateral_d,
            sigmaColor=config.bilateral_sigma_color,
            sigmaSpace=config.bilateral_sigma_space,
        )
    raise ValueError(f"Unsupported denoise method: {active_method}")


def adjust_lighting_and_contrast(
    image: np.ndarray,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    use_global_hist_eq: bool = False,
) -> np.ndarray:
    """Balance indoor lighting and contrast via CLAHE on LAB L-channel (or global hist-eq)."""
    image = validate_rgb_image(image)
    result = image.copy()

    if config.gamma != 1.0 and config.gamma > 0:
        inv_gamma = 1.0 / config.gamma
        lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8,
        )
        result = cv2.LUT(result, lut)

    if not config.enable_clahe and not use_global_hist_eq:
        return result

    lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    if use_global_hist_eq:
        l_enhanced = cv2.equalizeHist(l_channel)
    else:
        clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=config.clahe_tile_grid_size,
        )
        l_enhanced = clahe.apply(l_channel)

    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def enhance_camera_frame(
    frame: np.ndarray,
    keypoints_dict: dict[str, Any] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    keypoints_normalized: bool = False,
) -> tuple[np.ndarray, dict[str, tuple[float, float]], dict[str, int | float]]:
    """Enhance incoming camera frame quality (resize, denoise, and lighting/contrast balance)."""
    resized, transform_info = resize_with_padding(
        frame,
        target_size=(config.target_width, config.target_height),
        padding_color=config.padding_color,
    )
    denoised = denoise_image(resized, config=config)
    enhanced = adjust_lighting_and_contrast(denoised, config=config)
    mapped_keypoints = map_keypoints_to_resized(
        keypoints_dict,
        transform_info=transform_info,
        normalized=keypoints_normalized,
    )
    return enhanced, mapped_keypoints, transform_info


# Backward-compatible aliases
enhance_lighting = adjust_lighting_and_contrast
preprocess_frame = enhance_camera_frame
