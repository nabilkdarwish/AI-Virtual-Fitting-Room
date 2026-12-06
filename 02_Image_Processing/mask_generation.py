"""Clothing-agnostic image & mask generation and unified 02_Image_Processing pipeline."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

try:
    from .body_parsing import parse_body_parts
    from .clothing_segmentation import segment_clothing
    from .human_segmentation import HumanSegmenter
    from .image_enhancement import (
        dilate_mask,
        feather_mask_edges,
        refine_mask_morphology,
    )
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from .preprocessing import preprocess_frame
except ImportError:
    from body_parsing import parse_body_parts
    from clothing_segmentation import segment_clothing
    from human_segmentation import HumanSegmenter
    from image_enhancement import (
        dilate_mask,
        feather_mask_edges,
        refine_mask_morphology,
    )
    from image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from preprocessing import preprocess_frame


def create_agnostic_image(
    rgb_image: np.ndarray,
    agnostic_mask: np.ndarray,
    fill_color: tuple[int, int, int] = (128, 128, 128),
    alpha_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Erase the clothing region using a neutral gray fill while preserving skin and background."""
    if alpha_mask is None:
        alpha = (agnostic_mask >= 128).astype(np.float32)[:, :, None]
    else:
        alpha = np.clip(alpha_mask.astype(np.float32), 0.0, 1.0)[:, :, None]

    fill_layer = np.empty_like(rgb_image, dtype=np.float32)
    fill_layer[:, :] = np.array(fill_color, dtype=np.float32)

    blended = rgb_image.astype(np.float32) * (1.0 - alpha) + fill_layer * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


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
        keypoints_dict: dict[str, tuple[float, float]] | None = None,
        keypoints_normalized: bool = False,
        segmentation_method: str | None = None,
    ) -> dict[str, Any]:
        """Run preprocessing, human/clothing segmentation, body parsing, and agnostic generation."""
        t0 = time.perf_counter()

        processed_frame, mapped_kp, transform_info = preprocess_frame(
            frame,
            keypoints_dict=keypoints_dict,
            config=self.config,
            keypoints_normalized=keypoints_normalized,
        )

        seg_result = self.segmenter.segment(processed_frame, method=segmentation_method)
        person_mask = refine_mask_morphology(seg_result.person_mask, config=self.config)
        person_alpha = feather_mask_edges(person_mask, config=self.config)

        parsed_parts = parse_body_parts(
            processed_frame,
            person_mask,
            keypoints_dict=mapped_kp,
            multiclass_map=seg_result.multiclass_map,
            config=self.config,
        )

        clothing_out = segment_clothing(
            processed_frame,
            person_mask,
            keypoints_dict=mapped_kp,
            multiclass_map=seg_result.multiclass_map,
            parsed_parts=parsed_parts,
            config=self.config,
        )

        raw_clothing_mask = clothing_out["clothing_mask"]
        preserve_mask = clothing_out["preserve_mask"]

        refined_clothing = refine_mask_morphology(raw_clothing_mask, config=self.config)
        dilated_clothing = dilate_mask(
            refined_clothing,
            kernel_size=self.config.clothing_dilate_kernel_size,
            iterations=self.config.clothing_dilate_iterations,
        )
        agnostic_mask = cv2.bitwise_and(dilated_clothing, person_mask)
        agnostic_mask = cv2.bitwise_and(agnostic_mask, cv2.bitwise_not(preserve_mask))
        agnostic_alpha = feather_mask_edges(agnostic_mask, config=self.config)

        agnostic_image = create_agnostic_image(
            processed_frame,
            agnostic_mask=agnostic_mask,
            fill_color=self.config.agnostic_fill_color,
            alpha_mask=agnostic_alpha,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "processed_frame": processed_frame,
            "person_mask": person_mask,
            "person_alpha": person_alpha,
            "clothing_mask": refined_clothing,
            "preserve_mask": preserve_mask,
            "body_parse_map": clothing_out["body_parse_map"],
            "agnostic_mask": agnostic_mask,
            "agnostic_alpha": agnostic_alpha,
            "clothing_agnostic_image": agnostic_image,
            "keypoints_resized": mapped_kp,
            "transform_info": transform_info,
            "segmentation_method": seg_result.method_used,
            "latency_ms": round(latency_ms, 2),
        }


_DEFAULT_PIPELINE: ImageProcessingPipeline | None = None


def process_frame(
    frame: np.ndarray,
    keypoints_dict: dict[str, tuple[float, float]] | None = None,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    keypoints_normalized: bool = False,
    segmentation_method: str | None = None,
) -> dict[str, Any]:
    """Functional entry point for 02_Image_Processing using a cached pipeline."""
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
    )
