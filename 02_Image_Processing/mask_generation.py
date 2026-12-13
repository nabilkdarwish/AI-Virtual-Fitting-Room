"""Multi-mask clothing-agnostic generation and unified 02_Image_Processing pipeline."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

try:
    from .body_parsing import parse_body_parts
    from .clothing_segmentation import detect_clothing_region
    from .human_segmentation import HumanSegmentationResult, HumanSegmenter
    from .image_enhancement import (
        dilate_mask,
        feather_mask_edges,
        refine_mask_morphology,
    )
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from .preprocessing import enhance_camera_frame, resize_with_padding
except ImportError:
    from body_parsing import parse_body_parts
    from clothing_segmentation import detect_clothing_region
    from human_segmentation import HumanSegmentationResult, HumanSegmenter
    from image_enhancement import (
        dilate_mask,
        feather_mask_edges,
        refine_mask_morphology,
    )
    from image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from preprocessing import enhance_camera_frame, resize_with_padding


def create_agnostic_image(
    rgb_image: np.ndarray,
    agnostic_mask: np.ndarray,
    fill_color: tuple[int, int, int] = (128, 128, 128),
    alpha_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Erase the target clothing region using neutral gray while preserving skin and background."""
    if alpha_mask is None:
        alpha = (agnostic_mask >= 128).astype(np.float32)[:, :, None]
    else:
        alpha = np.clip(alpha_mask.astype(np.float32), 0.0, 1.0)[:, :, None]

    fill_layer = np.empty_like(rgb_image, dtype=np.float32)
    fill_layer[:, :] = np.array(fill_color, dtype=np.float32)

    blended = rgb_image.astype(np.float32) * (1.0 - alpha) + fill_layer * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _adaptive_dilate_kernel(config: ImageProcessingConfig, body_scale_px: float) -> int:
    """Scale clothing dilation slightly to subject size (children/slim vs broad/heavy builds)."""
    if not config.adaptive_body_scale or body_scale_px <= 0.0:
        return config.clothing_dilate_kernel_size
    if body_scale_px < 65.0:
        return 3
    if body_scale_px > 140.0:
        return 7
    return config.clothing_dilate_kernel_size


def _build_agnostic_triplet(
    raw_mask: np.ndarray,
    person_mask: np.ndarray,
    person_alpha: np.ndarray,
    preserve_mask: np.ndarray,
    processed_frame: np.ndarray,
    config: ImageProcessingConfig,
    dilate_k: int,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refine a garment mask, enforce strict non-overlap bounds, and build its agnostic image."""
    if not np.any(raw_mask):
        empty = np.zeros_like(person_mask)
        empty_alpha = np.zeros_like(person_alpha)
        return empty, empty.copy(), empty_alpha, processed_frame.copy()

    refined = refine_mask_morphology(raw_mask, config=config)
    dilated = dilate_mask(
        refined,
        kernel_size=dilate_k,
        iterations=config.clothing_dilate_iterations,
    )
    blocked = preserve_mask
    if exclude_mask is not None and np.any(exclude_mask):
        blocked = cv2.bitwise_or(preserve_mask, exclude_mask)

    agnostic_mask = cv2.bitwise_and(dilated, person_mask)
    agnostic_mask = cv2.bitwise_and(agnostic_mask, cv2.bitwise_not(blocked))

    # Clamp feathered alpha strictly inside person_alpha and outside blocked regions
    agnostic_alpha = feather_mask_edges(agnostic_mask, config=config)
    agnostic_alpha = np.minimum(agnostic_alpha, person_alpha)
    agnostic_alpha[blocked > 0] = 0.0

    agnostic_image = create_agnostic_image(
        processed_frame,
        agnostic_mask=agnostic_mask,
        fill_color=config.agnostic_fill_color,
        alpha_mask=agnostic_alpha,
    )
    return refined, agnostic_mask, agnostic_alpha, agnostic_image


class ImageProcessingPipeline:
    """End-to-end stateful pipeline for real-time 02_Image_Processing execution."""

    def __init__(self, config: ImageProcessingConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.segmenter = HumanSegmenter(config=config)

    def close(self) -> None:
        """Release underlying segmentation models."""
        self.segmenter.close()

    def process_frame(
        self,
        frame: np.ndarray,
        keypoints_dict: dict[str, Any] | None = None,
        keypoints_normalized: bool = False,
        segmentation_method: str | None = None,
        target_part: str = "auto",
        garment_mode: str = "auto",
    ) -> dict[str, Any]:
        """Run preprocessing, human/clothing segmentation, multi-mask generation, and agnostic output."""
        t0 = time.perf_counter()

        active_config = self.config
        if garment_mode != self.config.garment_mode:
            from dataclasses import replace

            active_config = replace(self.config, garment_mode=garment_mode)

        processed_frame, mapped_kp, transform_info = enhance_camera_frame(
            frame,
            keypoints_dict=keypoints_dict,
            config=active_config,
            keypoints_normalized=keypoints_normalized,
        )
        # Neural segmenters are trained on natural RGB contrast; only pass CLAHE image when severely dark
        natural_resized, _ = resize_with_padding(
            frame,
            target_size=(active_config.target_width, active_config.target_height),
            padding_color=active_config.padding_color,
        )
        non_pad = natural_resized[np.any(natural_resized > 8, axis=2)]
        mean_luma = float(non_pad.mean()) if len(non_pad) else 128.0
        seg_rgb = processed_frame if mean_luma < 65.0 else natural_resized

        if float(np.asarray(frame).std()) < 1.0:
            h_p, w_p = processed_frame.shape[:2]
            empty_mask = np.zeros((h_p, w_p), dtype=np.uint8)
            seg_result = HumanSegmentationResult(
                person_mask=empty_mask,
                confidence_mask=np.zeros((h_p, w_p), dtype=np.float32),
                multiclass_map=None,
                method_used=(segmentation_method or active_config.human_seg_method),
            )
        else:
            seg_result = self.segmenter.segment(seg_rgb, method=segmentation_method)
        person_mask = refine_mask_morphology(seg_result.person_mask, config=active_config)
        person_alpha = feather_mask_edges(person_mask, config=active_config)

        parsed_parts = parse_body_parts(
            seg_rgb,
            person_mask,
            keypoints_dict=mapped_kp,
            multiclass_map=seg_result.multiclass_map,
            config=active_config,
        )

        clothing_out = detect_clothing_region(
            seg_rgb,
            person_mask,
            keypoints_dict=mapped_kp,
            multiclass_map=seg_result.multiclass_map,
            parsed_parts=parsed_parts,
            config=active_config,
            target_part=target_part,
        )

        preserve_mask = clothing_out["preserve_mask"]
        body_profile = clothing_out.get("body_profile", {})
        dilate_k = _adaptive_dilate_kernel(
            active_config, float(body_profile.get("body_scale_px", 0.0))
        )
        structure = clothing_out["garment_structure"]
        upper_raw = clothing_out["upper_clothing_mask"]
        lower_raw = clothing_out["lower_clothing_mask"]

        upper_refined, upper_agnostic_mask, upper_agnostic_alpha, upper_agnostic_img = _build_agnostic_triplet(
            upper_raw,
            person_mask,
            person_alpha,
            preserve_mask,
            processed_frame,
            active_config,
            dilate_k,
            exclude_mask=lower_raw if structure == "two_piece" else None,
        )
        lower_refined, lower_agnostic_mask, lower_agnostic_alpha, lower_agnostic_img = _build_agnostic_triplet(
            lower_raw,
            person_mask,
            person_alpha,
            preserve_mask,
            processed_frame,
            active_config,
            dilate_k,
            exclude_mask=(
                cv2.bitwise_or(upper_raw, upper_agnostic_mask)
                if structure == "two_piece"
                else None
            ),
        )
        full_refined, full_agnostic_mask, full_agnostic_alpha, full_agnostic_img = _build_agnostic_triplet(
            clothing_out["full_clothing_mask"],
            person_mask,
            person_alpha,
            preserve_mask,
            processed_frame,
            active_config,
            dilate_k,
        )

        active_target = clothing_out["active_target"]
        if active_target == "full" and structure == "one_piece":
            active_clothing = full_refined
            agnostic_mask = full_agnostic_mask
            agnostic_alpha = full_agnostic_alpha
            agnostic_image = full_agnostic_img
        elif active_target == "lower":
            active_clothing = lower_refined
            agnostic_mask = lower_agnostic_mask
            agnostic_alpha = lower_agnostic_alpha
            agnostic_image = lower_agnostic_img
        elif active_target == "upper":
            active_clothing = upper_refined
            agnostic_mask = upper_agnostic_mask
            agnostic_alpha = upper_agnostic_alpha
            agnostic_image = upper_agnostic_img
        else:
            active_clothing = np.zeros_like(person_mask)
            agnostic_mask = np.zeros_like(person_mask)
            agnostic_alpha = np.zeros_like(person_alpha)
            agnostic_image = processed_frame.copy()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "processed_frame": processed_frame,
            "person_mask": person_mask,
            "person_alpha": person_alpha,
            "clothing_mask": active_clothing,
            "upper_clothing_mask": upper_refined,
            "lower_clothing_mask": lower_refined,
            "full_clothing_mask": full_refined,
            "preserve_mask": preserve_mask,
            "body_parse_map": clothing_out["body_parse_map"],
            "agnostic_mask": agnostic_mask,
            "agnostic_alpha": agnostic_alpha,
            "upper_agnostic_mask": upper_agnostic_mask,
            "lower_agnostic_mask": lower_agnostic_mask,
            "full_agnostic_mask": full_agnostic_mask,
            "clothing_agnostic_image": agnostic_image,
            "upper_agnostic_image": upper_agnostic_img,
            "lower_agnostic_image": lower_agnostic_img,
            "full_agnostic_image": full_agnostic_img,
            "garment_structure": clothing_out["garment_structure"],
            "active_target": active_target,
            "waist_split_y": clothing_out["waist_split_y"],
            "body_profile": body_profile,
            "keypoints_resized": mapped_kp,
            "transform_info": transform_info,
            "segmentation_method": seg_result.method_used,
            "latency_ms": round(latency_ms, 2),
        }

    generate_clothing_agnostic_mask = process_frame

    def process_cv_result(
        self,
        cv_result: Any,
        segmentation_method: str | None = None,
        target_part: str = "auto",
        garment_mode: str = "auto",
        catalog_clothing_type: str | None = None,
    ) -> dict[str, Any]:
        """Direct 01_Computer_Vision -> 02_Image_Processing bridge accepting a FrameResult."""
        if hasattr(cv_result, "to_handoff_tuple"):
            frame, keypoints_dict = cv_result.to_handoff_tuple()
        else:
            frame = getattr(cv_result, "frame", None)
            keypoints_dict = getattr(cv_result, "keypoints_dict", None)

        if frame is None:
            mirrored_bgr = getattr(cv_result, "mirrored_bgr_frame", None)
            if mirrored_bgr is None:
                raise ValueError("cv_result does not contain an RGB or mirrored BGR frame.")
            frame = cv2.cvtColor(mirrored_bgr, cv2.COLOR_BGR2RGB)

        resolved_target = resolve_target_part_from_catalog(catalog_clothing_type, target_part)
        out = self.process_frame(
            frame,
            keypoints_dict=keypoints_dict,
            keypoints_normalized=False,
            segmentation_method=segmentation_method,
            target_part=resolved_target,
            garment_mode=garment_mode,
        )
        out["cv_person_detected"] = bool(
            getattr(cv_result, "person_detected", keypoints_dict.get("person_detected", False) if isinstance(keypoints_dict, dict) else False)
        )
        out["cv_torso_metrics"] = (
            keypoints_dict.get("torso_metrics") if isinstance(keypoints_dict, dict) else None
        )
        return out


_DEFAULT_PIPELINE: ImageProcessingPipeline | None = None


def generate_clothing_agnostic_mask(
    frame: np.ndarray,
    keypoints_dict: dict[str, Any] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    keypoints_normalized: bool = False,
    segmentation_method: str | None = None,
    target_part: str = "auto",
    garment_mode: str = "auto",
) -> dict[str, Any]:
    """Unified 02_Image_Processing entry point generating masks and clothing-agnostic image."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None or _DEFAULT_PIPELINE.config != config:
        if _DEFAULT_PIPELINE is not None:
            _DEFAULT_PIPELINE.close()
        _DEFAULT_PIPELINE = ImageProcessingPipeline(config=config)
    return _DEFAULT_PIPELINE.process_frame(
        frame,
        keypoints_dict=keypoints_dict,
        keypoints_normalized=keypoints_normalized,
        segmentation_method=segmentation_method,
        target_part=target_part,
        garment_mode=garment_mode,
    )


# Backward-compatible alias
process_frame = generate_clothing_agnostic_mask


def process_cv_result(
    cv_result: Any,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    segmentation_method: str | None = None,
    target_part: str = "auto",
    garment_mode: str = "auto",
    catalog_clothing_type: str | None = None,
) -> dict[str, Any]:
    """Process a 01_Computer_Vision FrameResult directly using the cached pipeline."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None or _DEFAULT_PIPELINE.config != config:
        if _DEFAULT_PIPELINE is not None:
            _DEFAULT_PIPELINE.close()
        _DEFAULT_PIPELINE = ImageProcessingPipeline(config=config)
    return _DEFAULT_PIPELINE.process_cv_result(
        cv_result,
        segmentation_method=segmentation_method,
        target_part=target_part,
        garment_mode=garment_mode,
        catalog_clothing_type=catalog_clothing_type,
    )


def resolve_target_part_from_catalog(
    catalog_clothing_type: str | None,
    default_target: str = "auto",
) -> str:
    """Map catalog category names (Tops, Bottoms, Dresses) to target_part."""
    if not catalog_clothing_type:
        return default_target
    key = catalog_clothing_type.strip().casefold()
    if key in {
        "tops",
        "topwear",
        "shirts",
        "tshirts",
        "shirt",
        "tshirt",
        "jacket",
        "coat",
        "outerwear",
        "upper",
    }:
        return "upper"
    if key in {
        "bottoms",
        "bottomwear",
        "pants",
        "trousers",
        "jeans",
        "skirt",
        "track pants",
        "lower",
    }:
        return "lower"
    if key in {
        "dresses",
        "dress",
        "one_piece",
        "one-piece",
        "abaya",
        "thobe",
        "robe",
        "jumpsuit",
        "full",
    }:
        return "full"
    return default_target


def format_payload_for_ai_models(pipeline_output: dict[str, Any]) -> dict[str, Any]:
    """Extract the standardized handoff payload expected by 03_AI_Models (Mohamed Alaa)."""
    return {
        "person_image": pipeline_output["processed_frame"],
        "agnostic_image": pipeline_output["clothing_agnostic_image"],
        "clothing_mask": pipeline_output["agnostic_mask"],
        "upper_clothing_mask": pipeline_output["upper_agnostic_mask"],
        "lower_clothing_mask": pipeline_output["lower_agnostic_mask"],
        "full_clothing_mask": pipeline_output["full_agnostic_mask"],
        "upper_agnostic_image": pipeline_output["upper_agnostic_image"],
        "lower_agnostic_image": pipeline_output["lower_agnostic_image"],
        "full_agnostic_image": pipeline_output["full_agnostic_image"],
        "preserve_mask": pipeline_output["preserve_mask"],
        "garment_structure": pipeline_output["garment_structure"],
        "active_target": pipeline_output["active_target"],
        "waist_split_y": pipeline_output["waist_split_y"],
        "body_profile": pipeline_output["body_profile"],
    }


def format_payload_for_virtual_tryon(pipeline_output: dict[str, Any]) -> dict[str, Any]:
    """Extract the standardized handoff payload expected by 04_Virtual_TryOn (Nabil)."""
    return {
        "frame": pipeline_output["processed_frame"],
        "person_mask": pipeline_output["person_mask"],
        "person_alpha": pipeline_output["person_alpha"],
        "target_clothing_mask": pipeline_output["agnostic_mask"],
        "target_clothing_alpha": pipeline_output["agnostic_alpha"],
        "agnostic_image": pipeline_output["clothing_agnostic_image"],
        "foreground_preserve_mask": pipeline_output["preserve_mask"],
        "keypoints_resized": pipeline_output["keypoints_resized"],
        "transform_info": pipeline_output["transform_info"],
        "garment_structure": pipeline_output["garment_structure"],
        "active_target": pipeline_output["active_target"],
        "waist_split_y": pipeline_output["waist_split_y"],
        "body_profile": pipeline_output["body_profile"],
        "latency_ms": pipeline_output["latency_ms"],
    }


def _deliver_formatted_payload(
    formatter: Any,
    frame: np.ndarray,
    keypoints_dict: dict[str, Any] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    keypoints_normalized: bool = False,
    segmentation_method: str | None = None,
    target_part: str = "auto",
    garment_mode: str = "auto",
    catalog_clothing_type: str | None = None,
) -> dict[str, Any]:
    """Run process_frame once with catalog target resolution and apply the team handoff formatter."""
    resolved_target = resolve_target_part_from_catalog(catalog_clothing_type, target_part)
    output = generate_clothing_agnostic_mask(
        frame,
        keypoints_dict=keypoints_dict,
        config=config,
        keypoints_normalized=keypoints_normalized,
        segmentation_method=segmentation_method,
        target_part=resolved_target,
        garment_mode=garment_mode,
    )
    return formatter(output)


def deliver_to_ai_models(
    frame: np.ndarray,
    keypoints_dict: dict[str, Any] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    keypoints_normalized: bool = False,
    segmentation_method: str | None = None,
    target_part: str = "auto",
    garment_mode: str = "auto",
    catalog_clothing_type: str | None = None,
) -> dict[str, Any]:
    """Process a frame and return the exact isolated mask/agnostic bundle for 03_AI_Models."""
    return _deliver_formatted_payload(
        format_payload_for_ai_models,
        frame,
        keypoints_dict=keypoints_dict,
        config=config,
        keypoints_normalized=keypoints_normalized,
        segmentation_method=segmentation_method,
        target_part=target_part,
        garment_mode=garment_mode,
        catalog_clothing_type=catalog_clothing_type,
    )


def deliver_to_virtual_tryon(
    frame: np.ndarray,
    keypoints_dict: dict[str, Any] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    keypoints_normalized: bool = False,
    segmentation_method: str | None = None,
    target_part: str = "auto",
    garment_mode: str = "auto",
    catalog_clothing_type: str | None = None,
) -> dict[str, Any]:
    """Process a frame and return the full compositing/warping bundle for 04_Virtual_TryOn."""
    return _deliver_formatted_payload(
        format_payload_for_virtual_tryon,
        frame,
        keypoints_dict=keypoints_dict,
        config=config,
        keypoints_normalized=keypoints_normalized,
        segmentation_method=segmentation_method,
        target_part=target_part,
        garment_mode=garment_mode,
        catalog_clothing_type=catalog_clothing_type,
    )
