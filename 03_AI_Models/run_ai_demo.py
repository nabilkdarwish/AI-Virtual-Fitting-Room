"""One-click interactive runner for 03_AI_Models (Mohamed Alaa).

Open this file in VS Code and click the Run (▶) button — no terminal commands needed!

Controls inside the live window:
    [N] / [P] : Next / Previous garment from catalog
    [C]       : Switch between Live Laptop Webcam and Studio Photo mode
    [M]       : Toggle AI VTON (03_AI_Models) vs Naive Paste baseline
    [D]       : Toggle GPU (CUDA FP16) vs CPU Fallback (FP32)
    [S]       : Save current side-by-side snapshot to 03_AI_Models/experiments/
    [Q] / ESC : Quit
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path

# Keep laptop CPU & fans cool during live webcam inference
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import cv2
import numpy as np
import torch

cv2.setNumThreads(2)
torch.set_num_threads(4)

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for p in (PROJECT_ROOT, MODULE_DIR, PROJECT_ROOT / "01_Computer_Vision"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from camera_manager import CameraManager  # noqa: E402
from frame_processor import FrameProcessor  # noqa: E402
from vision_config import VisionConfig  # noqa: E402

ip_mod = importlib.import_module("02_Image_Processing")
ai_mod = importlib.import_module("03_AI_Models")
tryon_mod = importlib.import_module("04_Virtual_TryOn")
from model_evaluation import _build_naive_overlay_baseline, _find_demo_person_image  # noqa: E402


def _build_panel(
    person_rgb: np.ndarray,
    agnostic_rgb: np.ndarray,
    output_rgb: np.ndarray,
    *,
    garment_label: str,
    mode_label: str,
    source_label: str,
    device_label: str,
    latency_ms: float,
    vram_mb: float,
    panel_size: int = 384,
) -> np.ndarray:
    """Compose a clean 3-panel BGR view with HUD bar ready for cv2.imshow."""
    p1 = cv2.resize(person_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(agnostic_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(output_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    body_bgr = cv2.cvtColor(cv2.hconcat([p1, p2, p3]), cv2.COLOR_RGB2BGR)

    header_h = 56
    footer_h = 34
    w = body_bgr.shape[1]
    header = np.full((header_h, w, 3), (38, 28, 22), dtype=np.uint8)
    footer = np.full((footer_h, w, 3), (30, 24, 20), dtype=np.uint8)

    titles = [
        f"1. Input ({source_label}) - 01_CV",
        "2. Agnostic Mask - 02_IP",
        f"3. {mode_label} - 03_AI_Models",
    ]
    for idx, t in enumerate(titles):
        cv2.putText(
            header,
            t,
            (idx * panel_size + 12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (245, 248, 252),
            1,
            cv2.LINE_AA,
        )

    fps = 1000.0 / max(latency_ms, 1.0)
    status = (
        f"Garment: {garment_label}   |   Engine: {device_label}   |   "
        f"AI Latency: {latency_ms:.1f} ms ({fps:.1f} FPS)   |   VRAM: {vram_mb:.1f} MB"
    )
    cv2.putText(
        header,
        status,
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (130, 235, 195),
        1,
        cv2.LINE_AA,
    )

    controls = "[N/P] Next/Prev Garment   [C] Webcam/Photo   [M] AI/Naive   [D] GPU/CPU   [S] Save   [Q] Quit"
    cv2.putText(
        footer,
        controls,
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )
    return cv2.vconcat([header, body_bgr, footer])


def run_interactive_demo(start_with_webcam: bool = True, self_test: bool = False) -> None:
    """Launch the interactive 01_CV -> 02_IP -> 04_TryOn -> 03_AI_Models viewer."""
    prep = tryon_mod.GarmentPreparationPipeline()

    # Curated upright HD catalog pieces first, then remaining HD tops
    preferred = ["HDM028", "HDM001", "HDM044", "HDM003", "HDM015", "HDM029"]
    all_hd = prep.loader.list_items(hd_only=True, clothing_type="Tops")
    by_id = {g.product_id: g for g in all_hd}
    garments = [by_id[gid] for gid in preferred if gid in by_id]
    garments.extend([g for g in all_hd if g.product_id not in preferred][:10])
    if not garments:
        garments = prep.loader.list_items(clothing_type="Tops", limit=10)

    garment_idx = 0
    use_ai = True
    use_gpu = torch.cuda.is_available()

    studio_bgr = _find_demo_person_image()
    cam: CameraManager | None = None
    use_webcam = False

    if start_with_webcam and not self_test:
        try:
            cam = CameraManager(config=VisionConfig(camera_index=0, frame_width=640, frame_height=480))
            cam.open()
            ok, test_frame = cam.read_frame()
            if ok and test_frame is not None:
                use_webcam = True
                print("[OK] Laptop webcam opened! Press [C] anytime to switch to Studio Photo.")
            else:
                cam.release()
                cam = None
        except Exception as exc:
            print(f"[INFO] Webcam unavailable ({exc}) - starting in Studio Photo mode.")
            if cam is not None:
                cam.release()
                cam = None

    fp_live = FrameProcessor(config=VisionConfig(headless=True, static_image_mode=False, mirror_flip=True))
    fp_photo = FrameProcessor(config=VisionConfig(headless=True, static_image_mode=True, mirror_flip=False))
    ip_pipe = ip_mod.ImageProcessingPipeline(config=ip_mod.DEFAULT_CONFIG)
    ai_gpu = ai_mod.TryOnRefinerVTONModel(device="auto")
    ai_cpu = ai_mod.TryOnRefinerVTONModel(device="cpu")

    win_name = "03_AI_Models - Live Virtual Try-On Demo (Mohamed Alaa)"
    print(f"[READY] Loaded {len(garments)} garments. Primary device: {'CUDA FP16' if use_gpu else 'CPU FP32'}")

    cached_photo_cv = None
    cached_photo_ip = None

    try:
        while True:
            cur_garment = garments[garment_idx]

            if use_webcam and cam is not None:
                ok, raw_bgr = cam.read_frame()
                if not ok or raw_bgr is None:
                    use_webcam = False
                    continue
                cv_res = fp_live.process_frame(raw_bgr)
                ip_out = ip_pipe.process_cv_result(
                    cv_res,
                    segmentation_method="mediapipe_binary",
                    catalog_clothing_type=cur_garment.clothing_type,
                )
                src_label = "Webcam Live"
            else:
                if cached_photo_cv is None:
                    cached_photo_cv = fp_photo.process_frame(studio_bgr)
                    cached_photo_ip = ip_pipe.process_cv_result(
                        cached_photo_cv,
                        segmentation_method="mediapipe",
                        catalog_clothing_type="Tops",
                    )
                cv_res = cached_photo_cv
                ip_out = cached_photo_ip
                src_label = "Studio Photo"

            ai_inputs = prep.prepare_for_ai_models(
                garment=cur_garment,
                frame_or_cv_result=cv_res,
                ip_output=ip_out,
                warp_mode="tps",
                apply_temporal_smoothing=use_webcam,
            ).to_dict()
            req = ai_mod.TryOnInferenceRequest.from_handoff(ai_inputs)

            if use_ai:
                active_model = ai_gpu if use_gpu else ai_cpu
                res = active_model.infer(req)
                out_rgb = res.tryon_image
                mode_label = "AI VTON Output"
                dev_label = f"{res.device_used.upper()} {res.precision_used.upper()}"
                lat_ms = res.latency_ms
                vram_mb = res.peak_vram_mb
            else:
                t0 = time.perf_counter()
                out_rgb = _build_naive_overlay_baseline(req)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                mode_label = "Naive Paste Baseline"
                dev_label = "CPU (No AI)"
                vram_mb = 0.0

            canvas = _build_panel(
                req.person_image,
                req.agnostic_image,
                out_rgb,
                garment_label=f"{cur_garment.product_id} ({cur_garment.clothing_type})",
                mode_label=mode_label,
                source_label=src_label,
                device_label=dev_label,
                latency_ms=lat_ms,
                vram_mb=vram_mb,
            )

            if self_test:
                print(
                    f"[SELF-TEST OK] canvas={canvas.shape} garment={cur_garment.product_id} "
                    f"engine={dev_label} latency={lat_ms:.1f}ms vram={vram_mb:.1f}MB"
                )
                return

            cv2.imshow(win_name, canvas)
            wait_ms = 1 if use_webcam else 60
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("n"), ord("N"), 83):
                garment_idx = (garment_idx + 1) % len(garments)
            elif key in (ord("p"), ord("P"), 81):
                garment_idx = (garment_idx - 1) % len(garments)
            elif key in (ord("m"), ord("M")):
                use_ai = not use_ai
            elif key in (ord("d"), ord("D")):
                if torch.cuda.is_available():
                    use_gpu = not use_gpu
            elif key in (ord("c"), ord("C")):
                if use_webcam:
                    use_webcam = False
                else:
                    if cam is None:
                        try:
                            cam = CameraManager(config=VisionConfig(camera_index=0, frame_width=640, frame_height=480))
                            cam.open()
                            use_webcam = True
                        except Exception as exc:
                            print(f"[INFO] Could not open webcam: {exc}")
                            cam = None
                    else:
                        use_webcam = True
            elif key in (ord("s"), ord("S")):
                out_dir = MODULE_DIR / "experiments"
                out_dir.mkdir(parents=True, exist_ok=True)
                save_path = out_dir / f"live_snapshot_{cur_garment.product_id}.png"
                cv2.imwrite(str(save_path), canvas)
                print(f"[SAVED] Snapshot written to: {save_path}")

            # Exit gracefully if user clicks the window X button
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if not self_test:
            cv2.destroyAllWindows()
        if cam is not None:
            cam.release()
        fp_live.close()
        fp_photo.close()
        ip_pipe.close()
        ai_gpu.unload()
        ai_cpu.unload()


if __name__ == "__main__":
    is_self_test = "--self-test" in sys.argv
    start_photo = "--photo" in sys.argv
    run_interactive_demo(start_with_webcam=not start_photo, self_test=is_self_test)
