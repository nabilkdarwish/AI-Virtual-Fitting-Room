"""Human foreground segmentation via MediaPipe Tasks ImageSegmenter and classical baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from .preprocessing import validate_rgb_image
except ImportError:
    from image_processing_config import DEFAULT_CONFIG, ImageProcessingConfig
    from preprocessing import validate_rgb_image

# MediaPipe selfie_multiclass_256x256 class IDs
MP_CLASS_BACKGROUND = 0
MP_CLASS_HAIR = 1
MP_CLASS_BODY_SKIN = 2
MP_CLASS_FACE_SKIN = 3
MP_CLASS_CLOTHES = 4
MP_CLASS_OTHERS = 5


@dataclass
class HumanSegmentationResult:
    """Structured output returned by human segmentation."""

    person_mask: np.ndarray  # uint8 binary mask (0 or 255)
    confidence_mask: np.ndarray  # float32 foreground probability in [0.0, 1.0]
    multiclass_map: np.ndarray | None  # uint8 label map if multiclass model used
    method_used: str


class HumanSegmenter:
    """Reusable human segmenter supporting MediaPipe Tasks and classical baselines."""

    def __init__(self, config: ImageProcessingConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self._segmenters: dict[str, Any] = {}

    def _resolve_model_path(self, prefer_multiclass: bool) -> tuple[Path | None, bool]:
        multiclass_path = Path(self.config.multiclass_model_path)
        binary_path = Path(self.config.binary_model_path)

        if prefer_multiclass and multiclass_path.is_file():
            return multiclass_path, True
        if binary_path.is_file():
            return binary_path, False
        if multiclass_path.is_file():
            return multiclass_path, True
        return None, False

    def _get_mediapipe_segmenter(self, model_path: Path) -> Any:
        key = str(model_path.resolve())
        if key not in self._segmenters:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            options = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=key),
                running_mode=vision.RunningMode.IMAGE,
                output_confidence_masks=True,
                output_category_mask=True,
            )
            self._segmenters[key] = vision.ImageSegmenter.create_from_options(options)
        return self._segmenters[key]

    def close(self) -> None:
        """Release cached MediaPipe segmenter resources."""
        for seg in self._segmenters.values():
            try:
                seg.close()
            except Exception:
                pass
        self._segmenters.clear()

    def _segment_mediapipe(
        self,
        rgb_image: np.ndarray,
        prefer_multiclass: bool,
    ) -> HumanSegmentationResult | None:
        model_path, is_multiclass = self._resolve_model_path(prefer_multiclass=prefer_multiclass)
        if model_path is None:
            return None

        import mediapipe as mp

        segmenter = self._get_mediapipe_segmenter(model_path)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_image))
        result = segmenter.segment(mp_image)

        h, w = rgb_image.shape[:2]
        multiclass_map: np.ndarray | None = None

        if is_multiclass:
            bg_prob = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
            confidence = np.clip(1.0 - bg_prob, 0.0, 1.0)
            if result.category_mask is not None:
                multiclass_map = np.squeeze(result.category_mask.numpy_view()).astype(np.uint8)
                if multiclass_map.shape != (h, w):
                    multiclass_map = cv2.resize(
                        multiclass_map, (w, h), interpolation=cv2.INTER_NEAREST
                    )
            method_name = "mediapipe_multiclass"
        else:
            confidence = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
            confidence = np.clip(confidence, 0.0, 1.0)
            method_name = "mediapipe_binary"

        if confidence.shape != (h, w):
            confidence = cv2.resize(confidence, (w, h), interpolation=cv2.INTER_LINEAR)

        raw_mask = (confidence >= self.config.human_seg_threshold).astype(np.uint8) * 255
        min_area = max(64, int(self.config.min_person_area_ratio * h * w))
        person_mask = _keep_largest_component(raw_mask, min_area=min_area)
        if not np.any(person_mask):
            multiclass_map = None

        return HumanSegmentationResult(
            person_mask=person_mask,
            confidence_mask=confidence,
            multiclass_map=multiclass_map,
            method_used=method_name,
        )

    def _segment_otsu(self, rgb_image: np.ndarray) -> HumanSegmentationResult:
        """Classical baseline: background-difference + Otsu thresholding + largest component."""
        h, w = rgb_image.shape[:2]
        lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB).astype(np.float32)

        border = max(4, min(h, w) // 20)
        border_pixels = np.concatenate(
            [
                lab[:border, :, :].reshape(-1, 3),
                lab[-border:, :, :].reshape(-1, 3),
                lab[:, :border, :].reshape(-1, 3),
                lab[:, -border:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_median = np.median(border_pixels, axis=0)
        dist = np.linalg.norm(lab - bg_median, axis=2)
        if float(dist.max()) <= 1e-5:
            empty = np.zeros((h, w), dtype=np.uint8)
            return HumanSegmentationResult(empty, empty.astype(np.float32), None, "otsu")

        dist_u8 = np.clip((dist / float(dist.max())) * 255.0, 0, 255).astype(np.uint8)
        _, thresh = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = _keep_largest_component(thresh)
        return HumanSegmentationResult(
            person_mask=mask,
            confidence_mask=(mask.astype(np.float32) / 255.0),
            multiclass_map=None,
            method_used="otsu",
        )

    def _segment_grabcut(self, rgb_image: np.ndarray) -> HumanSegmentationResult:
        """Classical baseline: OpenCV GrabCut initialized with a central person rectangle."""
        h, w = rgb_image.shape[:2]
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        gc_mask = np.zeros((h, w), dtype=np.uint8)
        rect = (
            max(1, int(w * 0.12)),
            max(1, int(h * 0.04)),
            max(2, int(w * 0.76)),
            max(2, int(h * 0.92)),
        )
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)

        try:
            cv2.grabCut(
                bgr,
                gc_mask,
                rect,
                bgd_model,
                fgd_model,
                self.config.grabcut_iterations,
                cv2.GC_INIT_WITH_RECT,
            )
            fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            mask = _keep_largest_component(fg)
        except cv2.error:
            return self._segment_otsu(rgb_image)

        return HumanSegmentationResult(
            person_mask=mask,
            confidence_mask=(mask.astype(np.float32) / 255.0),
            multiclass_map=None,
            method_used="grabcut",
        )

    def segment(
        self,
        rgb_image: np.ndarray,
        method: str | None = None,
    ) -> HumanSegmentationResult:
        """Segment the human foreground from the background using the configured method."""
        rgb_image = validate_rgb_image(rgb_image)
        active = (method or self.config.human_seg_method).lower()

        if float(rgb_image.std()) < 1e-3:
            empty = np.zeros(rgb_image.shape[:2], dtype=np.uint8)
            return HumanSegmentationResult(empty, empty.astype(np.float32), None, active)

        if active in ("mediapipe", "mediapipe_multiclass"):
            res = self._segment_mediapipe(rgb_image, prefer_multiclass=True)
            if res is not None:
                return res
            return self._segment_grabcut(rgb_image)

        if active == "mediapipe_binary":
            res = self._segment_mediapipe(rgb_image, prefer_multiclass=False)
            if res is not None:
                return res
            return self._segment_grabcut(rgb_image)

        if active == "grabcut":
            return self._segment_grabcut(rgb_image)

        if active == "otsu":
            return self._segment_otsu(rgb_image)

        raise ValueError(f"Unsupported human segmentation method: {active}")


def _keep_largest_component(binary_mask: np.ndarray, min_area: int = 64) -> np.ndarray:
    """Keep only the largest foreground connected component above min_area pixels."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return binary_mask.copy()
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    if areas[largest_idx - 1] < min_area:
        return np.zeros_like(binary_mask)
    return np.where(labels == largest_idx, 255, 0).astype(np.uint8)


_DEFAULT_SEGMENTER: HumanSegmenter | None = None


def isolate_person_from_background(
    rgb_image: np.ndarray,
    config: ImageProcessingConfig = DEFAULT_CONFIG,
    method: str | None = None,
) -> HumanSegmentationResult:
    """Isolate the human foreground from the room background using a cached HumanSegmenter."""
    global _DEFAULT_SEGMENTER
    if _DEFAULT_SEGMENTER is None or _DEFAULT_SEGMENTER.config != config:
        if _DEFAULT_SEGMENTER is not None:
            _DEFAULT_SEGMENTER.close()
        _DEFAULT_SEGMENTER = HumanSegmenter(config=config)
    return _DEFAULT_SEGMENTER.segment(rgb_image, method=method)


# Backward-compatible alias
segment_human = isolate_person_from_background
