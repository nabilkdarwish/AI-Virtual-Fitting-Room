"""Formal structural contracts (Protocols & DTOs) enforcing Dependency Inversion across modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class TryOnResult:
    """Complete output DTO of one Virtual Try-On execution step."""

    final_frame: np.ndarray  # (H, W, 3) uint8 RGB
    success: bool
    status_message: str
    mode_used: str  # "neural_tps", "fast_warp_tps", "fast_warp_perspective", "fast_warp_affine", "ai_enhanced", "passthrough"
    pose_source: str
    segmentation_method: str
    tracking_status: str = "IDLE"
    detection_status: str = "UNKNOWN"
    alignment_status: str = "UNKNOWN"
    timings_ms: dict[str, float] = field(default_factory=dict)
    landmarks: dict[str, Any] = field(default_factory=dict)
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def fps(self) -> float:
        total = float(self.timings_ms.get("total_ms", 0.0))
        return round(1000.0 / total, 2) if total > 0.0 else 0.0


@runtime_checkable
class PoseBridgeProtocol(Protocol):
    """Contract for Module 01 (01_Computer_Vision) pose estimation & temporal tracking."""

    pose_backend: str
    pose_backend_note: str

    def reset_temporal_state(self) -> None: ...

    def estimate_pose(
        self,
        rgb_frame: np.ndarray,
        smooth: bool = True,
    ) -> tuple[dict[str, Any], str, str, str]: ...

    def close(self) -> None: ...


@runtime_checkable
class ImageProcessingBridgeProtocol(Protocol):
    """Contract for Module 02 (02_Image_Processing) preprocessing, segmentation & mask synthesis."""

    available: bool
    note: str

    def process(
        self,
        rgb_frame: np.ndarray,
        landmarks: dict[str, Any] | None = None,
        keypoints_normalized: bool = False,
        segmentation_method: str | None = None,
    ) -> dict[str, Any] | None: ...

    def close(self) -> None: ...


@runtime_checkable
class GenerativeModelBridgeProtocol(Protocol):
    """Contract for Module 03 (03_AI_Models) optional generative diffusion try-on."""

    available: bool
    note: str

    def infer(
        self,
        agnostic_image: np.ndarray,
        garment_rgb: np.ndarray,
        agnostic_mask: np.ndarray,
        person_rgb: np.ndarray,
    ) -> np.ndarray | None: ...


@runtime_checkable
class NeuralRefinerProtocol(Protocol):
    """Contract for trained real-time PyTorch neural try-on synthesis refiner."""

    available: bool
    note: str

    def reload(self) -> bool: ...

    def refine(
        self,
        person_rgb: np.ndarray,
        agnostic_rgb: np.ndarray,
        warped_rgb: np.ndarray,
        warped_alpha: np.ndarray,
        agnostic_mask: np.ndarray | None,
        preserve_mask: np.ndarray | None,
        person_mask: np.ndarray | None,
    ) -> Any | None: ...
