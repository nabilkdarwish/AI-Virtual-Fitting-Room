"""Public package for 04_Virtual_TryOn (Nabil — Team Leader).

Complete end-to-end Virtual Try-On Engine uniting all 4 core modules:
1. `GarmentLoader` & `GarmentItem` / `LoadedGarment` / `GarmentPart`: catalog, modesty filter, RGBA isolation, 3-part rigging
2. `GarmentAligner` & `AlignmentGeometry` / `ArticulatedPartGeometry`: mirror-invariant articulated body alignment
3. `GarmentWarper` & `WarpedGarmentResult`: ROI-bounded 3-part TPS, Perspective, and Affine cloth warping
4. `prepare_inputs_for_ai_models` & `GarmentPreparationPipeline`: standardized handoff to `03_AI_Models`
5. `GarmentRenderer` & `RenderedTryOnLayer`: AI detail refinement, fast geometric fallback, and multi-garment outfit layering
6. `TryOnCompositor` & `CompositedFrame`: native HD camera-space un-padding, seamless blending, and Before/After views
7. `VirtualTryOnEngine` & `TryOnFrameOutput`: unified real-time engine ready for `05_Frontend_Backend`
"""

from __future__ import annotations

try:
    from .ai_handoff import (
        AIModelInputBundle,
        GarmentPreparationPipeline,
        align_and_warp_garment,
        prepare_inputs_for_ai_models,
    )
    from .compositor import CompositedFrame, TryOnCompositor, unpad_from_square_canvas
    from .garment_alignment import (
        AlignmentGeometry,
        ArticulatedPartGeometry,
        GarmentAligner,
        TemporalAlignmentSmoother,
        normalize_body_keypoints,
    )
    from .garment_loader import (
        GarmentItem,
        GarmentLoader,
        GarmentPart,
        LoadedGarment,
        extract_garment_anchors,
        extract_garment_parts,
        is_garment_modest,
        normalize_clothing_type,
    )
    from .garment_warping import GarmentWarper, WarpedGarmentResult
    from .rendering import GarmentRenderer, RenderedTryOnLayer
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
    from .tryon_engine import TryOnFrameOutput, VirtualTryOnEngine
except ImportError:
    from ai_handoff import (
        AIModelInputBundle,
        GarmentPreparationPipeline,
        align_and_warp_garment,
        prepare_inputs_for_ai_models,
    )
    from compositor import CompositedFrame, TryOnCompositor, unpad_from_square_canvas
    from garment_alignment import (
        AlignmentGeometry,
        ArticulatedPartGeometry,
        GarmentAligner,
        TemporalAlignmentSmoother,
        normalize_body_keypoints,
    )
    from garment_loader import (
        GarmentItem,
        GarmentLoader,
        GarmentPart,
        LoadedGarment,
        extract_garment_anchors,
        extract_garment_parts,
        is_garment_modest,
        normalize_clothing_type,
    )
    from garment_warping import GarmentWarper, WarpedGarmentResult
    from rendering import GarmentRenderer, RenderedTryOnLayer
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
    from tryon_engine import TryOnFrameOutput, VirtualTryOnEngine

__all__ = [
    # config
    "TryOnConfig",
    "DEFAULT_TRYON_CONFIG",
    # garment Loading & Catalog
    "GarmentItem",
    "GarmentPart",
    "LoadedGarment",
    "GarmentLoader",
    "extract_garment_anchors",
    "extract_garment_parts",
    "is_garment_modest",
    "normalize_clothing_type",
    # alignment & Keypoints
    "AlignmentGeometry",
    "ArticulatedPartGeometry",
    "GarmentAligner",
    "TemporalAlignmentSmoother",
    "normalize_body_keypoints",
    # geometric Warping
    "GarmentWarper",
    "WarpedGarmentResult",
    # standardized Handoff to 03_AI_Models (Mohamed Alaa)
    "AIModelInputBundle",
    "GarmentPreparationPipeline",
    "align_and_warp_garment",
    "prepare_inputs_for_ai_models",
    # rendering & Full-HD Compositing
    "GarmentRenderer",
    "RenderedTryOnLayer",
    "TryOnCompositor",
    "CompositedFrame",
    "unpad_from_square_canvas",
    # unified Real-Time Virtual Try-On Engine
    "VirtualTryOnEngine",
    "TryOnFrameOutput",
]
