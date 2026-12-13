"""Public integration package for 02_Image_Processing.

Organized cleanly by the five core team deliverables:
1. Camera frame quality & lighting enhancement (`enhance_camera_frame`, `adjust_lighting_and_contrast`, `denoise_image`)
2. Human segmentation (`isolate_person_from_background`, `segment_human`, `HumanSegmenter`)
3. Clothing segmentation & Clothing-Agnostic Mask generation (`detect_clothing_region`, `generate_clothing_agnostic_mask`)
4. Morphological refinement & edge feathering (`refine_and_feather_mask`, `refine_mask_morphology`, `feather_mask_edges`)
5. Team handoff to 03_AI_Models (Mohamed Alaa) & 04_Virtual_TryOn (Nabil):
   `deliver_to_ai_models`, `deliver_to_virtual_tryon`, `format_payload_for_ai_models`, `format_payload_for_virtual_tryon`
"""

from __future__ import annotations

try:
    from .body_parsing import detect_skin_mask, parse_body_parts
    from .clothing_segmentation import detect_clothing_region, segment_clothing
    from .human_segmentation import (
        HumanSegmentationResult,
        HumanSegmenter,
        isolate_person_from_background,
        segment_human,
    )
    from .image_enhancement import (
        dilate_mask,
        erode_mask,
        feather_mask_edges,
        refine_and_feather_mask,
        refine_mask_morphology,
    )
    from .image_processing_config import DEFAULT_CONFIG, VTON_HIGHRES_CONFIG, ImageProcessingConfig
    from .mask_generation import (
        ImageProcessingPipeline,
        create_agnostic_image,
        deliver_to_ai_models,
        deliver_to_virtual_tryon,
        format_payload_for_ai_models,
        format_payload_for_virtual_tryon,
        generate_clothing_agnostic_mask,
        process_cv_result,
        process_frame,
        resolve_target_part_from_catalog,
    )
    from .preprocessing import (
        adjust_lighting_and_contrast,
        denoise_image,
        enhance_camera_frame,
        enhance_lighting,
        map_keypoints_to_resized,
        preprocess_frame,
        resize_with_padding,
        validate_rgb_image,
    )
except ImportError:
    from body_parsing import detect_skin_mask, parse_body_parts
    from clothing_segmentation import detect_clothing_region, segment_clothing
    from human_segmentation import (
        HumanSegmentationResult,
        HumanSegmenter,
        isolate_person_from_background,
        segment_human,
    )
    from image_enhancement import (
        dilate_mask,
        erode_mask,
        feather_mask_edges,
        refine_and_feather_mask,
        refine_mask_morphology,
    )
    from image_processing_config import DEFAULT_CONFIG, VTON_HIGHRES_CONFIG, ImageProcessingConfig
    from mask_generation import (
        ImageProcessingPipeline,
        create_agnostic_image,
        deliver_to_ai_models,
        deliver_to_virtual_tryon,
        format_payload_for_ai_models,
        format_payload_for_virtual_tryon,
        generate_clothing_agnostic_mask,
        process_cv_result,
        process_frame,
        resolve_target_part_from_catalog,
    )
    from preprocessing import (
        adjust_lighting_and_contrast,
        denoise_image,
        enhance_camera_frame,
        enhance_lighting,
        map_keypoints_to_resized,
        preprocess_frame,
        resize_with_padding,
        validate_rgb_image,
    )

__all__ = [
    # Config
    "DEFAULT_CONFIG",
    "VTON_HIGHRES_CONFIG",
    "ImageProcessingConfig",
    # 1. Camera Frame Quality & Lighting Enhancement
    "enhance_camera_frame",
    "adjust_lighting_and_contrast",
    "preprocess_frame",
    "enhance_lighting",
    "denoise_image",
    "resize_with_padding",
    "map_keypoints_to_resized",
    "validate_rgb_image",
    # 2. Human Segmentation
    "isolate_person_from_background",
    "segment_human",
    "HumanSegmenter",
    "HumanSegmentationResult",
    # 3. Clothing & Clothing-Agnostic Mask Generation
    "detect_clothing_region",
    "segment_clothing",
    "generate_clothing_agnostic_mask",
    "process_cv_result",
    "process_frame",
    "create_agnostic_image",
    "parse_body_parts",
    "detect_skin_mask",
    "ImageProcessingPipeline",
    # 4. Mask Morphological Refinement & Edge Feathering
    "refine_and_feather_mask",
    "refine_mask_morphology",
    "feather_mask_edges",
    "dilate_mask",
    "erode_mask",
    # 5. Team Handoff (Nabil & Mohamed Alaa)
    "deliver_to_ai_models",
    "deliver_to_virtual_tryon",
    "format_payload_for_ai_models",
    "format_payload_for_virtual_tryon",
    "resolve_target_part_from_catalog",
]
