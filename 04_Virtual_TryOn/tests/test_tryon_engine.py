"""End-to-end integration tests for 04_Virtual_TryOn rendering, HD compositing, and VirtualTryOnEngine."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_DIR.parent
for p in (PROJECT_ROOT, MODULE_DIR, PROJECT_ROOT / "01_Computer_Vision", PROJECT_ROOT / "03_AI_Models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

tryon = importlib.import_module("04_Virtual_TryOn")
from model_evaluation import _find_demo_person_image  # noqa: E402


def test_unpad_compositor_preserves_native_camera_resolution_and_views() -> None:
    """Compositor must un-pad square working layers back to native non-square camera resolution."""
    orig_rgb = np.full((480, 640, 3), (200, 210, 220), dtype=np.uint8)
    # Simulate 384x384 letterbox transform_info for 640x480 -> resized 384x288, pad_top=48
    t_info = {
        "src_width": 640,
        "src_height": 480,
        "resized_width": 384,
        "resized_height": 288,
        "pad_left": 0,
        "pad_top": 48,
    }
    rendered_sq = np.full((384, 384, 3), (30, 140, 70), dtype=np.uint8)
    alpha_sq = np.zeros((384, 384), dtype=np.float32)
    alpha_sq[100:260, 120:264] = 1.0

    layer = tryon.RenderedTryOnLayer(
        rendered_rgb=rendered_sq,
        effective_alpha=alpha_sq,
        mode_used="ai_neural",
        clothing_type="Tops",
        latency_ms=1.0,
    )
    comp = tryon.TryOnCompositor()
    res = comp.composite(orig_rgb, layer, transform_info=t_info, apply_temporal_polish=True)

    # Exact native camera resolution restored with ZERO black letterbox bars!
    assert res.output_rgb.shape == (480, 640, 3)
    assert res.output_bgr.shape == (480, 640, 3)
    assert res.garment_alpha_full.shape == (480, 640)
    # Corner pixel (outside garment) stays 100% original native RGB
    np.testing.assert_array_equal(res.output_rgb[5, 5], orig_rgb[5, 5])
    # Center pixel (inside garment) carries rendered green cloth
    assert int(res.output_rgb[240, 320, 1]) > 120

    # Display views produce exact expected shapes
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    assert comp.build_view(orig_bgr, res.output_bgr, mode="mirror").shape == (480, 640, 3)
    assert comp.build_view(orig_bgr, res.output_bgr, mode="split").shape == (480, 640, 3)
    assert comp.build_view(orig_bgr, res.output_bgr, mode="side_by_side").shape == (480, 1280, 3)


def test_virtual_tryon_engine_single_outfit_and_fallback_modes() -> None:
    """Verify full 4-module VirtualTryOnEngine: single top, full outfit (top+pants), kids, and geometric fallback."""
    adult_bgr = _find_demo_person_image()
    boy_path = PROJECT_ROOT / "Dataset" / "Samples" / "sample_boy_fullbody.jpg"
    boy_bgr = cv2.imread(str(boy_path)) if boy_path.is_file() else adult_bgr

    with tryon.VirtualTryOnEngine(device="auto") as engine:
        # 1. Catalog filtering works across categories & colors
        men_tops = engine.list_catalog(target_category="Men", clothing_type="Tops", hd_only=True)
        assert len(men_tops) >= 5
        boys_items = engine.list_catalog(target_category="Boys", hd_only=True)
        assert len(boys_items) >= 2

        # 2. Single Top (AI Neural CUDA FP16 or CPU)
        out_top = engine.process_frame(
            adult_bgr,
            garment_id="HDM_W01",
            live_mode=False,
            use_ai=True,
            view_mode="mirror",
        )
        assert out_top.person_detected is True
        assert out_top.output_bgr.shape == adult_bgr.shape
        assert out_top.active_mode == "ai_neural"
        assert out_top.active_garment_ids == ["HDM_W01"]

        # 3. Full Simultaneous Outfit (Top + Pants together on Adult!)
        out_outfit = engine.process_frame(
            adult_bgr,
            top_id="HDM_W02",
            bottom_id="HDM_B02",
            live_mode=False,
            use_ai=True,
            view_mode="split",
        )
        assert out_outfit.person_detected is True
        assert out_outfit.active_mode == "outfit_layered"
        assert out_outfit.active_garment_ids == ["HDM_W02", "HDM_B02"]
        assert out_outfit.output_bgr.shape == adult_bgr.shape

        # 4. Kids Full Outfit (Boys Sweatshirt + Boys Jeans) in Fast Geometric mode
        out_kid_fast = engine.process_frame(
            boy_bgr,
            top_id="HDB_T01",
            bottom_id="HDB_B01",
            live_mode=False,
            use_ai=False,
            view_mode="mirror",
        )
        assert out_kid_fast.person_detected is True
        assert out_kid_fast.active_mode == "outfit_layered"
        assert out_kid_fast.output_bgr.shape == boy_bgr.shape

        # 5. Live async webcam mode on non-square 640x480 restores exact 640x480 with zero letterbox bars
        cam_like = cv2.resize(adult_bgr, (640, 480), interpolation=cv2.INTER_AREA)
        engine.select_garment("HDM_W01")
        out_live = engine.process_frame(cam_like, live_mode=True, use_ai=True, view_mode="mirror")
        assert out_live.output_bgr.shape == (480, 640, 3)
        status = engine.get_status()
        assert status["active_top_id"] == "HDM_W01"
        assert status["total_latency_ms"] > 0.0
