"""Unit, VRAM/fallback, evaluation, and full E2E pipeline tests for 03_AI_Models."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

MODULE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_DIR.parent
CV_DIR = PROJECT_ROOT / "01_Computer_Vision"

for p in (PROJECT_ROOT, MODULE_DIR, CV_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ai_models = importlib.import_module("03_AI_Models")
tryon = importlib.import_module("04_Virtual_TryOn")
from frame_processor import FrameProcessor  # noqa: E402
from pose_estimation import BasePoseDetector, LandmarkPoint, PoseDetectionOutput  # noqa: E402
from vision_config import VisionConfig  # noqa: E402


def _make_dummy_request(h: int = 512, w: int = 512) -> ai_models.TryOnInferenceRequest:
    person = np.full((h, w, 3), (215, 215, 220), dtype=np.uint8)
    cv2.circle(person, (w // 2, 95), 38, (220, 175, 145), -1)  # face
    cv2.rectangle(person, (170, 160), (342, 345), (160, 55, 55), -1)  # old shirt

    agnostic = person.copy()
    agnostic[160:345, 170:342] = (128, 128, 128)

    clothing_mask = np.zeros((h, w), dtype=np.uint8)
    clothing_mask[160:345, 170:342] = 255

    preserve_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(preserve_mask, (w // 2, 95), 40, 255, -1)

    person_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(person_mask, (w // 2, 95), 40, 255, -1)
    person_mask[150:460, 160:352] = 255

    aligned_rgb = np.full((h, w, 3), (255, 255, 255), dtype=np.uint8)
    aligned_rgb[160:345, 170:342] = (35, 105, 205)  # new blue shirt
    aligned_alpha = np.zeros((h, w), dtype=np.float32)
    aligned_alpha[160:345, 170:342] = 1.0

    return ai_models.TryOnInferenceRequest(
        person_image=person,
        agnostic_image=agnostic,
        clothing_mask=clothing_mask,
        aligned_garment_rgb=aligned_rgb,
        aligned_garment_alpha=aligned_alpha,
        preserve_mask=preserve_mask,
        person_mask=person_mask,
    )


def test_model_research_matrix_and_hardware_selection() -> None:
    matrix_4gb = ai_models.evaluate_hardware_compatibility(available_vram_gb=3.63, require_realtime=True)
    by_id = {r["model_id"]: r for r in matrix_4gb}
    assert by_id["tryon_refiner"]["verdict"] == "COMPATIBLE_SELECTED"
    assert by_id["idm_vton"]["verdict"] == "INCOMPATIBLE_EXCEEDS_VRAM"
    assert by_id["catvton"]["verdict"] == "INCOMPATIBLE_EXCEEDS_VRAM"
    assert ai_models.select_best_model_for_hardware(available_vram_gb=3.63) == "tryon_refiner"

    md = ai_models.generate_research_comparison_markdown(available_vram_gb=3.63)
    assert "TryOnRefinerUNet" in md and "VITON-HD" in md and "IDM-VTON" in md


def test_model_loader_loads_trained_checkpoint_strict() -> None:
    loader = ai_models.ModelLoader()
    handle = loader.load_tryon_refiner(device="cpu", strict=True)
    assert handle.model_id == "tryon_refiner"
    assert handle.param_count > 1_000_000
    assert handle.input_size > 0
    assert handle.checkpoint_size_mb > 1.0


def test_model_manager_vram_monitor_and_cpu_fallback() -> None:
    mgr = ai_models.ModelManager()
    snap = mgr.get_vram_status()
    assert snap.total_mb >= 0.0

    handle = mgr.get_model("tryon_refiner", device="auto")
    # Explicitly test graceful fallback_to_cpu transition
    cpu_handle = mgr.fallback_to_cpu(handle, reason="Simulated OOM test")
    assert cpu_handle.device == "cpu"
    assert cpu_handle.use_fp16 is False
    assert mgr.last_fallback_reason == "Simulated OOM test"
    mgr.unload_all()


def test_vton_inference_preserves_face_background_and_applies_new_garment() -> None:
    req = _make_dummy_request()
    model = ai_models.TryOnRefinerVTONModel(device="auto")
    try:
        res = model.infer(req)
        assert res.tryon_image.shape == (512, 512, 3)
        assert res.tryon_image.dtype == np.uint8
        assert res.composition_mask.shape == (512, 512)
        assert res.effective_alpha.shape == (512, 512)
        assert res.latency_ms > 0.0

        # Face center & room corner must stay untouched
        np.testing.assert_array_equal(res.tryon_image[95, 256], req.person_image[95, 256])
        np.testing.assert_array_equal(res.tryon_image[10, 10], req.person_image[10, 10])

        # Center of torso must shift from red (old shirt) toward blue (new garment)
        torso_px = res.tryon_image[250, 256]
        assert int(torso_px[2]) > int(torso_px[0]) + 30

        metrics = ai_models.evaluate_tryon_pair(
            res.tryon_image,
            req.person_image,
            preserve_mask=req.preserve_mask,
            garment_mask=req.clothing_mask,
        )
        assert metrics["preserve_zone_mae"] < 0.5
        assert metrics["preserve_zone_psnr_db"] >= 45.0
    finally:
        model.unload()


class _StubPose(BasePoseDetector):
    def detect(self, rgb_frame: np.ndarray) -> PoseDetectionOutput:
        h, w = rgb_frame.shape[:2]

        def _lm(idx: int, name: str, nx: float, ny: float) -> LandmarkPoint:
            return LandmarkPoint(
                index=idx, name=name, x=nx, y=ny, z=0.0,
                pixel_x=int(round(nx * (w - 1))), pixel_y=int(round(ny * (h - 1))),
                confidence=0.96, visible=True,
            )

        return PoseDetectionOutput(
            person_detected=True,
            overall_confidence=0.96,
            landmarks={
                "nose": _lm(0, "nose", 0.50, 0.22),
                "left_shoulder": _lm(11, "left_shoulder", 0.62, 0.37),
                "right_shoulder": _lm(12, "right_shoulder", 0.38, 0.37),
                "left_elbow": _lm(13, "left_elbow", 0.69, 0.56),
                "right_elbow": _lm(14, "right_elbow", 0.31, 0.56),
                "left_wrist": _lm(15, "left_wrist", 0.66, 0.72),
                "right_wrist": _lm(16, "right_wrist", 0.34, 0.72),
                "left_hip": _lm(23, "left_hip", 0.58, 0.67),
                "right_hip": _lm(24, "right_hip", 0.42, 0.67),
            },
        )


def test_full_chain_01_cv_02_ip_04_tryon_03_ai_models() -> None:
    """End-to-end integration test from 01_Computer_Vision through 03_AI_Models."""
    bgr = np.full((480, 640, 3), (230, 226, 222), dtype=np.uint8)
    cx = 320
    cv2.circle(bgr, (cx, 105), 36, (140, 175, 225), -1)
    cv2.rectangle(bgr, (cx - 82, 165), (cx + 82, 325), (185, 85, 45), -1)
    cv2.rectangle(bgr, (cx - 65, 325), (cx - 10, 465), (65, 50, 45), -1)
    cv2.rectangle(bgr, (cx + 10, 325), (cx + 65, 465), (65, 50, 45), -1)

    fp = FrameProcessor(
        config=VisionConfig(headless=True, mirror_flip=False, smoothing_method="none"),
        detector=_StubPose(),
    )
    try:
        cv_res = fp.process_frame(bgr)
        ai_inputs = tryon.prepare_inputs_for_ai_models(
            garment="HDM001",
            frame_or_cv_result=cv_res,
            warp_mode="tps",
            segmentation_method="grabcut",
        )
        res = ai_models.run_vton_inference(ai_inputs)
        assert res.tryon_image.shape == (512, 512, 3)
        assert res.model_id == "tryon_refiner"
        expected_dev = "cuda" if torch.cuda.is_available() else "cpu"
        assert res.device_used == expected_dev
    finally:
        fp.close()
