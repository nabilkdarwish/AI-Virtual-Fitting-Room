"""Unified abstract model interface for 03_AI_Models (plug-and-play VTON contract)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class TryOnInferenceRequest:
    """Standardized input contract received from 02_Image_Processing (Metwally) & 04_Virtual_TryOn (Nabil)."""

    person_image: np.ndarray  # uint8 (H, W, 3) RGB
    agnostic_image: np.ndarray  # uint8 (H, W, 3) RGB
    clothing_mask: np.ndarray  # uint8 (H, W) 0/255 active agnostic target region
    aligned_garment_rgb: np.ndarray  # uint8 (H, W, 3) RGB aligned & warped garment from Nabil
    aligned_garment_alpha: np.ndarray  # float32 (H, W) in [0.0, 1.0] (or uint8 0..255)
    aligned_garment_rgba: np.ndarray | None = None  # straight RGBA (eliminates white border halos)
    preserve_mask: np.ndarray | None = None  # uint8 (H, W) 0/255 face, hair, neck, hands, shoes
    person_mask: np.ndarray | None = None  # uint8 (H, W) 0/255 foreground person silhouette
    garment_rgb: np.ndarray | None = None  # optional flat isolated garment RGB (for diffusion VTON)
    garment_mask: np.ndarray | None = None  # optional flat isolated garment mask
    keypoints_resized: dict[str, tuple[float, float]] = field(default_factory=dict)
    torso_anchors: dict[str, Any] = field(default_factory=dict)
    garment_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_handoff(cls, ai_inputs: dict[str, Any]) -> TryOnInferenceRequest:
        """Build a typed request directly from `04_Virtual_TryOn.prepare_inputs_for_ai_models(...)`."""
        person = ai_inputs.get("person_image")
        agnostic = ai_inputs.get("agnostic_image")
        cloth_mask = ai_inputs.get("clothing_mask")
        aligned_rgb = ai_inputs.get("aligned_garment_rgb")
        aligned_alpha = ai_inputs.get("aligned_garment_alpha")

        if person is None or aligned_rgb is None:
            raise ValueError(
                "ai_inputs must contain at least 'person_image' and 'aligned_garment_rgb'."
            )
        if agnostic is None:
            agnostic = person.copy()
        if cloth_mask is None:
            cloth_mask = ai_inputs.get(
                "aligned_garment_mask",
                np.zeros(person.shape[:2], dtype=np.uint8),
            )
        if aligned_alpha is None:
            m = ai_inputs.get("aligned_garment_mask")
            if m is not None:
                aligned_alpha = (m.astype(np.float32) / 255.0).clip(0.0, 1.0)
            else:
                aligned_alpha = np.ones(person.shape[:2], dtype=np.float32)

        return cls(
            person_image=person,
            agnostic_image=agnostic,
            clothing_mask=cloth_mask,
            aligned_garment_rgb=aligned_rgb,
            aligned_garment_alpha=aligned_alpha,
            aligned_garment_rgba=ai_inputs.get("aligned_garment_rgba"),
            preserve_mask=ai_inputs.get("preserve_mask"),
            person_mask=ai_inputs.get("person_mask"),
            garment_rgb=ai_inputs.get("garment_rgb"),
            garment_mask=ai_inputs.get("garment_mask"),
            keypoints_resized=dict(ai_inputs.get("keypoints_resized") or {}),
            torso_anchors=dict(ai_inputs.get("torso_anchors") or {}),
            garment_metadata=dict(ai_inputs.get("garment_metadata") or {}),
        )


@dataclass
class TryOnInferenceResult:
    """Standardized output contract returned by 03_AI_Models to 04_Virtual_TryOn (Nabil)."""

    tryon_image: np.ndarray  # uint8 (H, W, 3) RGB photorealistic synthesized try-on output
    rendered_layer_rgb: np.ndarray  # uint8 (H, W, 3) RGB raw neural rendered garment/torso layer
    composition_mask: np.ndarray  # float32 (H, W) learned blending mask in [0.0, 1.0]
    effective_alpha: np.ndarray  # float32 (H, W) final edit alpha applied over person_image
    model_id: str
    device_used: str  # "cuda" | "cpu"
    precision_used: str  # "fp16" | "fp32"
    latency_ms: float
    peak_vram_mb: float = 0.0
    fallback_triggered: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tryon_image": self.tryon_image,
            "rendered_layer_rgb": self.rendered_layer_rgb,
            "composition_mask": self.composition_mask,
            "effective_alpha": self.effective_alpha,
            "model_id": self.model_id,
            "device_used": self.device_used,
            "precision_used": self.precision_used,
            "latency_ms": self.latency_ms,
            "peak_vram_mb": self.peak_vram_mb,
            "fallback_triggered": self.fallback_triggered,
            "metadata": self.metadata,
        }


class BaseVTONModel(ABC):
    """Abstract base class enabling seamless model swapping across VTON architectures."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Unique identifier for this VTON backend."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether underlying weights are initialized and ready for inference."""

    @abstractmethod
    def infer(self, request: TryOnInferenceRequest) -> TryOnInferenceResult:
        """Synthesize a photorealistic try-on image from the standardized request."""

    def infer_from_handoff(self, ai_inputs: dict[str, Any]) -> TryOnInferenceResult:
        """Convenience method accepting `04_Virtual_TryOn.prepare_inputs_for_ai_models(...)` directly."""
        return self.infer(TryOnInferenceRequest.from_handoff(ai_inputs))

    def unload(self) -> None:
        """Release model weights and clear GPU cache if applicable."""
