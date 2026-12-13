"""Public package for 04_Virtual_TryOn (Nabil — Team Leader).

Currently provides the verified Stage 1–3 garment preparation & AI handoff pipeline so
03_AI_Models (Mohamed Alaa) can immediately consume aligned/warped garments and body keypoints:
1. `GarmentLoader` & `GarmentItem` / `LoadedGarment`: catalog loading, modesty filter, RGBA isolation
2. `GarmentAligner` & `AlignmentGeometry`: body-to-garment alignment (full-body & close-up laptop)
3. `GarmentWarper` & `WarpedGarmentResult`: TPS, Perspective, and Affine cloth warping
4. `prepare_inputs_for_ai_models` & `align_and_warp_garment`: standardized handoff to `03_AI_Models`
"""

from __future__ import annotations

try:
    from .ai_handoff import (
        AIModelInputBundle,
        GarmentPreparationPipeline,
        align_and_warp_garment,
        prepare_inputs_for_ai_models,
    )
    from .garment_alignment import (
        AlignmentGeometry,
        GarmentAligner,
        TemporalAlignmentSmoother,
        normalize_body_keypoints,
    )
    from .garment_loader import (
        GarmentItem,
        GarmentLoader,
        LoadedGarment,
        extract_garment_anchors,
        is_garment_modest,
        normalize_clothing_type,
    )
    from .garment_warping import GarmentWarper, WarpedGarmentResult
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from ai_handoff import (
        AIModelInputBundle,
        GarmentPreparationPipeline,
        align_and_warp_garment,
        prepare_inputs_for_ai_models,
    )
    from garment_alignment import (
        AlignmentGeometry,
        GarmentAligner,
        TemporalAlignmentSmoother,
        normalize_body_keypoints,
    )
    from garment_loader import (
        GarmentItem,
        GarmentLoader,
        LoadedGarment,
        extract_garment_anchors,
        is_garment_modest,
        normalize_clothing_type,
    )
    from garment_warping import GarmentWarper, WarpedGarmentResult
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig

__all__ = [
    # Config
    "TryOnConfig",
    "DEFAULT_TRYON_CONFIG",
    # Garment Loading & Catalog
    "GarmentItem",
    "LoadedGarment",
    "GarmentLoader",
    "extract_garment_anchors",
    "is_garment_modest",
    "normalize_clothing_type",
    # Alignment & Keypoints
    "AlignmentGeometry",
    "GarmentAligner",
    "TemporalAlignmentSmoother",
    "normalize_body_keypoints",
    # Geometric Warping
    "GarmentWarper",
    "WarpedGarmentResult",
    # Standardized Handoff to 03_AI_Models (Mohamed Alaa)
    "AIModelInputBundle",
    "GarmentPreparationPipeline",
    "align_and_warp_garment",
    "prepare_inputs_for_ai_models",
]
