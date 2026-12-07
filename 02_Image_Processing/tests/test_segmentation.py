"""Unit and pipeline tests for human segmentation, body parsing, clothing isolation, and agnostic masking."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from human_segmentation import HumanSegmenter  # noqa: E402
from image_processing_config import DEFAULT_CONFIG  # noqa: E402
from mask_generation import ImageProcessingPipeline, process_frame  # noqa: E402


def _build_synthetic_person_scene(
    height: int = 480,
    width: int = 640,
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    """Create a deterministic RGB person scene with visible skin, shirt, and overlapping hand."""
    image = np.full((height, width, 3), (220, 225, 232), dtype=np.uint8)
    # Slight background texture
    image[:, ::16] = (210, 215, 224)

    cx = width // 2
    skin_rgb = (224, 172, 138)
    hair_rgb = (40, 32, 28)
    shirt_rgb = (35, 95, 195)
    pants_rgb = (45, 52, 68)

    # Head + hair + neck
    cv2.circle(image, (cx, 105), 42, hair_rgb, -1)
    cv2.circle(image, (cx, 114), 34, skin_rgb, -1)
    cv2.rectangle(image, (cx - 16, 142), (cx + 16, 175), skin_rgb, -1)

    # Upper-body shirt + sleeves
    cv2.rectangle(image, (cx - 78, 172), (cx + 78, 330), shirt_rgb, -1)
    cv2.line(image, (cx - 78, 190), (cx - 125, 275), shirt_rgb, 26)
    cv2.line(image, (cx + 78, 190), (cx + 125, 275), shirt_rgb, 26)

    # Forearms + hands (left hand resting across chest)
    cv2.line(image, (cx - 125, 275), (cx - 130, 335), skin_rgb, 18)
    cv2.circle(image, (cx - 130, 342), 16, skin_rgb, -1)

    cv2.line(image, (cx + 125, 275), (cx + 25, 250), skin_rgb, 18)
    cv2.circle(image, (cx + 20, 248), 18, skin_rgb, -1)

    # Lower body
    cv2.rectangle(image, (cx - 65, 330), (cx - 10, 465), pants_rgb, -1)
    cv2.rectangle(image, (cx + 10, 330), (cx + 65, 465), pants_rgb, -1)

    keypoints = {
        "nose": (float(cx), 114.0),
        "left_shoulder": (float(cx + 74), 185.0),
        "right_shoulder": (float(cx - 74), 185.0),
        "left_elbow": (float(cx + 125), 275.0),
        "right_elbow": (float(cx - 125), 275.0),
        "left_wrist": (float(cx + 20), 248.0),
        "right_wrist": (float(cx - 130), 342.0),
        "left_hip": (float(cx + 55), 330.0),
        "right_hip": (float(cx - 55), 330.0),
    }
    return image, keypoints


def test_human_segmenter_methods_return_valid_masks() -> None:
    scene, _ = _build_synthetic_person_scene()
    segmenter = HumanSegmenter(config=DEFAULT_CONFIG)
    try:
        for method in ("otsu", "grabcut", "mediapipe_binary", "mediapipe"):
            res = segmenter.segment(scene, method=method)
            assert res.person_mask.shape == scene.shape[:2]
            assert res.person_mask.dtype == np.uint8
            assert set(np.unique(res.person_mask)).issubset({0, 255})
            assert res.confidence_mask.shape == scene.shape[:2]
            assert res.confidence_mask.dtype == np.float32
    finally:
        segmenter.close()


def test_full_pipeline_preserves_face_and_hands_and_creates_agnostic() -> None:
    scene, keypoints = _build_synthetic_person_scene()
    pipeline = ImageProcessingPipeline(config=DEFAULT_CONFIG)
    try:
        # Use grabcut explicitly on synthetic vector drawing, plus test mediapipe run
        out = pipeline.process_frame(scene, keypoints_dict=keypoints, segmentation_method="grabcut")

        expected_keys = {
            "processed_frame",
            "person_mask",
            "person_alpha",
            "clothing_mask",
            "preserve_mask",
            "body_parse_map",
            "agnostic_mask",
            "agnostic_alpha",
            "clothing_agnostic_image",
            "keypoints_resized",
            "transform_info",
            "segmentation_method",
            "latency_ms",
        }
        assert expected_keys.issubset(out.keys())
        assert out["processed_frame"].shape == (512, 512, 3)
        assert out["clothing_agnostic_image"].shape == (512, 512, 3)
        assert out["person_mask"].shape == (512, 512)
        assert np.count_nonzero(out["person_mask"]) > 5000
        assert np.count_nonzero(out["clothing_mask"]) > 2000
        assert np.count_nonzero(out["preserve_mask"]) > 1000

        # Ensure face & overlapping left wrist remain protected (not erased by agnostic_mask)
        nose_x, nose_y = map(int, map(round, out["keypoints_resized"]["nose"]))
        wrist_x, wrist_y = map(int, map(round, out["keypoints_resized"]["left_wrist"]))
        assert out["preserve_mask"][nose_y, nose_x] == 255
        assert out["agnostic_mask"][nose_y, nose_x] == 0
        assert out["preserve_mask"][wrist_y, wrist_x] == 255
        assert out["agnostic_mask"][wrist_y, wrist_x] == 0
    finally:
        pipeline.close()


def test_empty_background_frame_does_not_crash() -> None:
    blank = np.full((360, 480, 3), 180, dtype=np.uint8)
    out = process_frame(blank, keypoints_dict=None)
    assert out["processed_frame"].shape == (512, 512, 3)
    assert np.count_nonzero(out["clothing_mask"]) == 0
    assert np.count_nonzero(out["agnostic_mask"]) == 0
    assert out["latency_ms"] >= 0.0


def test_real_sample_photo_mediapipe_pipeline_when_present() -> None:
    sample_path = MODULE_DIR.parent / "Dataset" / "Samples" / "female_sample_1.png"
    if not sample_path.is_file():
        return
    bgr = cv2.imread(str(sample_path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    out = process_frame(rgb, keypoints_dict=None, segmentation_method="mediapipe")
    assert out["segmentation_method"] == "mediapipe_multiclass"
    assert np.count_nonzero(out["person_mask"]) > 15000
    assert np.count_nonzero(out["clothing_mask"]) > 3000
    assert np.count_nonzero(out["preserve_mask"]) > 2000
    assert np.count_nonzero(out["agnostic_mask"]) > 3000
