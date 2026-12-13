"""Standardized handoff from 04_Virtual_TryOn (Nabil) -> 03_AI_Models (Mohamed Alaa).

Delivers the exact inputs documented in `03_AI_Models/README.md`:
- Aligned & warped garment image (`aligned_garment_rgb`, `aligned_garment_rgba`, `aligned_garment_mask`)
  plus clean flat garment (`garment_rgb`, `garment_mask`)
- Body keypoints (`keypoints_resized`, `keypoints_normalized`, `torso_anchors`) in the exact
  coordinate space of `02_Image_Processing` (`person_image` / `agnostic_image`)
- Optional full merged bundle combining `01_Computer_Vision` + `02_Image_Processing` + `04_Virtual_TryOn`
"""

from __future__ import annotations

import importlib
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .garment_alignment import AlignmentGeometry, GarmentAligner
    from .garment_loader import GarmentItem, GarmentLoader, LoadedGarment
    from .garment_warping import GarmentWarper, WarpedGarmentResult
    from .tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig
except ImportError:
    from garment_alignment import AlignmentGeometry, GarmentAligner
    from garment_loader import GarmentItem, GarmentLoader, LoadedGarment
    from garment_warping import GarmentWarper, WarpedGarmentResult
    from tryon_config import DEFAULT_TRYON_CONFIG, PROJECT_ROOT, TryOnConfig


@dataclass
class AIModelInputBundle:
    """Typed payload handed off to 03_AI_Models (Mohamed Alaa) for VTON inference & evaluation."""

    # Aligned & flat garment outputs (from Nabil — 04_Virtual_TryOn)
    aligned_garment_rgb: np.ndarray  # uint8 (H, W, 3) RGB aligned to person torso
    aligned_garment_rgba: np.ndarray  # uint8 (H, W, 4) RGBA aligned to person torso
    aligned_garment_mask: np.ndarray  # uint8 (H, W) binary 0/255
    aligned_garment_alpha: np.ndarray  # float32 (H, W) in [0.0, 1.0]
    garment_rgb: np.ndarray  # uint8 (hg, wg, 3) clean isolated flat garment RGB
    garment_mask: np.ndarray  # uint8 (hg, wg) clean isolated flat garment mask 0/255

    # Body keypoints & torso geometry (from Youssef 01_CV aligned into 02_IP space by Nabil)
    keypoints_resized: dict[str, tuple[float, float]]
    keypoints_normalized: dict[str, tuple[float, float]]
    torso_anchors: dict[str, Any]
    alignment_geometry: AlignmentGeometry
    warp_mode: str
    garment_metadata: dict[str, Any] = field(default_factory=dict)

    # Person / agnostic / mask outputs (from Mohamed Metwally — 02_Image_Processing, when provided)
    person_image: np.ndarray | None = None
    agnostic_image: np.ndarray | None = None
    clothing_mask: np.ndarray | None = None
    preserve_mask: np.ndarray | None = None
    person_mask: np.ndarray | None = None
    garment_structure: str | None = None
    active_target: str | None = None
    waist_split_y: int | None = None
    body_profile: dict[str, Any] = field(default_factory=dict)
    transform_info: dict[str, int | float] = field(default_factory=dict)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the flat dictionary contract expected by 03_AI_Models.model_interface."""
        return {
            # From 02_Image_Processing (Mohamed Metwally)
            "person_image": self.person_image,
            "agnostic_image": self.agnostic_image,
            "clothing_mask": self.clothing_mask,
            "preserve_mask": self.preserve_mask,
            "person_mask": self.person_mask,
            "garment_structure": self.garment_structure,
            "active_target": self.active_target,
            "waist_split_y": self.waist_split_y,
            "body_profile": self.body_profile,
            "transform_info": self.transform_info,
            # From 04_Virtual_TryOn (Nabil) + 01_Computer_Vision (Youssef)
            "aligned_garment_rgb": self.aligned_garment_rgb,
            "aligned_garment_rgba": self.aligned_garment_rgba,
            "aligned_garment_mask": self.aligned_garment_mask,
            "aligned_garment_alpha": self.aligned_garment_alpha,
            "garment_rgb": self.garment_rgb,
            "garment_mask": self.garment_mask,
            "keypoints_resized": self.keypoints_resized,
            "keypoints_normalized": self.keypoints_normalized,
            "torso_anchors": self.torso_anchors,
            "warp_mode": self.warp_mode,
            "garment_metadata": self.garment_metadata,
            "latency_ms": self.latency_ms,
        }


class GarmentPreparationPipeline:
    """Reusable pipeline aligning & warping garments to body keypoints for 03_AI_Models and 04_TryOn."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config
        self.loader = GarmentLoader(config=config)
        self.aligner = GarmentAligner(config=config)
        self.warper = GarmentWarper(config=config)

    def reset_temporal_state(self) -> None:
        self.aligner.reset_temporal_state()

    def align_and_warp(
        self,
        garment: str | Path | GarmentItem | LoadedGarment | np.ndarray,
        keypoints_source: Any,
        target_shape: tuple[int, int],
        clothing_type: str | None = None,
        clothing_mask: np.ndarray | None = None,
        transform_info: dict[str, int | float] | None = None,
        keypoints_normalized: bool = False,
        warp_mode: str | None = None,
        apply_temporal_smoothing: bool = False,
    ) -> tuple[LoadedGarment, AlignmentGeometry, WarpedGarmentResult]:
        """Load, align, and warp a garment onto the body in target_shape (H, W)."""
        loaded = self.loader.load(garment, clothing_type=clothing_type)
        alignment = self.aligner.align(
            garment=loaded,
            keypoints_source=keypoints_source,
            target_shape=target_shape,
            clothing_mask=clothing_mask,
            transform_info=transform_info,
            keypoints_normalized=keypoints_normalized,
            apply_temporal_smoothing=apply_temporal_smoothing,
        )
        warped = self.warper.warp(loaded, alignment, mode=warp_mode)
        return loaded, alignment, warped

    def prepare_for_ai_models(
        self,
        garment: str | Path | GarmentItem | LoadedGarment | np.ndarray,
        frame_or_cv_result: Any | None = None,
        ip_output: dict[str, Any] | None = None,
        keypoints_dict: Any | None = None,
        clothing_type: str | None = None,
        warp_mode: str | None = None,
        segmentation_method: str | None = None,
        apply_temporal_smoothing: bool = False,
    ) -> AIModelInputBundle:
        """Build the complete standardized input bundle for 03_AI_Models (Mohamed Alaa).

        Accepts either:
        - `ip_output`: precomputed output dict from `02_Image_Processing.process_frame` / `process_cv_result`, OR
        - `frame_or_cv_result`: raw RGB frame or `01_Computer_Vision.FrameResult` (runs `02_Image_Processing`
          automatically if `ip_output` is None).
        """
        t0 = time.perf_counter()
        loaded = self.loader.load(garment, clothing_type=clothing_type)
        resolved_ctype = clothing_type or loaded.clothing_type

        # Resolve 02_Image_Processing output if caller did not pass it already
        if ip_output is None and frame_or_cv_result is not None:
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))
            ip_mod = importlib.import_module("02_Image_Processing")
            if hasattr(frame_or_cv_result, "to_handoff_tuple"):
                ip_output = ip_mod.process_cv_result(
                    frame_or_cv_result,
                    segmentation_method=segmentation_method,
                    catalog_clothing_type=resolved_ctype,
                )
            else:
                target_part = ip_mod.resolve_target_part_from_catalog(resolved_ctype, "auto")
                ip_output = ip_mod.process_frame(
                    frame_or_cv_result,
                    keypoints_dict=keypoints_dict,
                    segmentation_method=segmentation_method,
                    target_part=target_part,
                )

        if ip_output is not None:
            person_img = ip_output.get("processed_frame", ip_output.get("person_image"))
            if person_img is None:
                raise ValueError("ip_output must contain 'processed_frame' or 'person_image'.")
            target_h, target_w = person_img.shape[:2]
            active_mask = ip_output.get("agnostic_mask", ip_output.get("clothing_mask"))
            # Prefer already-resized keypoints from 02_Image_Processing; fallback to projecting raw keypoints
            kp_resized = ip_output.get("keypoints_resized")
            if kp_resized:
                kp_src = kp_resized
                t_info = None
            else:
                kp_src = keypoints_dict if keypoints_dict is not None else frame_or_cv_result
                t_info = ip_output.get("transform_info")
        elif frame_or_cv_result is not None:
            if hasattr(frame_or_cv_result, "frame") and frame_or_cv_result.frame is not None:
                person_img = frame_or_cv_result.frame
            elif isinstance(frame_or_cv_result, np.ndarray):
                person_img = frame_or_cv_result
            else:
                raise ValueError("Unable to determine target frame shape from frame_or_cv_result.")
            target_h, target_w = person_img.shape[:2]
            active_mask = None
            kp_src = keypoints_dict if keypoints_dict is not None else frame_or_cv_result
            t_info = None
        else:
            raise ValueError("Provide either `ip_output` or `frame_or_cv_result`.")

        alignment = self.aligner.align(
            garment=loaded,
            keypoints_source=kp_src,
            target_shape=(target_h, target_w),
            clothing_mask=active_mask,
            transform_info=t_info,
            apply_temporal_smoothing=apply_temporal_smoothing,
        )
        warped = self.warper.warp(loaded, alignment, mode=warp_mode)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AIModelInputBundle(
            aligned_garment_rgb=warped.aligned_garment_rgb,
            aligned_garment_rgba=warped.aligned_garment_rgba,
            aligned_garment_mask=warped.aligned_garment_mask,
            aligned_garment_alpha=warped.aligned_garment_alpha,
            garment_rgb=loaded.rgb,
            garment_mask=(loaded.alpha_mask >= self.config.alpha_threshold).astype(np.uint8) * 255,
            keypoints_resized=alignment.keypoints_px,
            keypoints_normalized=alignment.keypoints_norm,
            torso_anchors=alignment.torso_anchors,
            alignment_geometry=alignment,
            warp_mode=warped.warp_mode,
            garment_metadata=loaded.metadata,
            person_image=person_img,
            agnostic_image=ip_output.get("clothing_agnostic_image", ip_output.get("agnostic_image"))
            if ip_output
            else None,
            clothing_mask=active_mask,
            preserve_mask=ip_output.get("preserve_mask") if ip_output else None,
            person_mask=ip_output.get("person_mask") if ip_output else None,
            garment_structure=ip_output.get("garment_structure") if ip_output else None,
            active_target=ip_output.get("active_target") if ip_output else None,
            waist_split_y=ip_output.get("waist_split_y") if ip_output else None,
            body_profile=ip_output.get("body_profile", {}) if ip_output else {},
            transform_info=ip_output.get("transform_info", {}) if ip_output else {},
            latency_ms=total_ms,
        )


_DEFAULT_PREP: GarmentPreparationPipeline | None = None


def _get_default_prep(config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> GarmentPreparationPipeline:
    global _DEFAULT_PREP
    if _DEFAULT_PREP is None or _DEFAULT_PREP.config != config:
        _DEFAULT_PREP = GarmentPreparationPipeline(config=config)
    return _DEFAULT_PREP


def align_and_warp_garment(
    garment: str | Path | GarmentItem | LoadedGarment | np.ndarray,
    keypoints_source: Any,
    target_shape: tuple[int, int],
    clothing_type: str | None = None,
    clothing_mask: np.ndarray | None = None,
    transform_info: dict[str, int | float] | None = None,
    warp_mode: str | None = None,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> dict[str, Any]:
    """Quick helper returning aligned garment images/masks + normalized body keypoints."""
    loaded, alignment, warped = _get_default_prep(config).align_and_warp(
        garment=garment,
        keypoints_source=keypoints_source,
        target_shape=target_shape,
        clothing_type=clothing_type,
        clothing_mask=clothing_mask,
        transform_info=transform_info,
        warp_mode=warp_mode,
    )
    return {
        "aligned_garment_rgb": warped.aligned_garment_rgb,
        "aligned_garment_rgba": warped.aligned_garment_rgba,
        "aligned_garment_mask": warped.aligned_garment_mask,
        "aligned_garment_alpha": warped.aligned_garment_alpha,
        "garment_rgb": loaded.rgb,
        "garment_mask": (loaded.alpha_mask >= config.alpha_threshold).astype(np.uint8) * 255,
        "keypoints_resized": alignment.keypoints_px,
        "keypoints_normalized": alignment.keypoints_norm,
        "torso_anchors": alignment.torso_anchors,
        "warp_mode": warped.warp_mode,
        "garment_metadata": loaded.metadata,
        "latency_ms": warped.latency_ms,
    }


def prepare_inputs_for_ai_models(
    garment: str | Path | GarmentItem | LoadedGarment | np.ndarray,
    frame_or_cv_result: Any | None = None,
    ip_output: dict[str, Any] | None = None,
    keypoints_dict: Any | None = None,
    clothing_type: str | None = None,
    warp_mode: str | None = None,
    segmentation_method: str | None = None,
    config: TryOnConfig = DEFAULT_TRYON_CONFIG,
) -> dict[str, Any]:
    """One-call handoff returning the full dictionary contract for 03_AI_Models (Mohamed Alaa)."""
    bundle = _get_default_prep(config).prepare_for_ai_models(
        garment=garment,
        frame_or_cv_result=frame_or_cv_result,
        ip_output=ip_output,
        keypoints_dict=keypoints_dict,
        clothing_type=clothing_type,
        warp_mode=warp_mode,
        segmentation_method=segmentation_method,
    )
    return bundle.to_dict()
