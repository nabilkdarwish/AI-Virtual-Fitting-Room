"""One-click interactive real-time runner for 03_AI_Models (Mohamed Alaa).

Open this file in VS Code and click the Run (▶) button — no terminal commands needed!

Performance architecture (low-lag real-time laptop mirror):
- Background worker thread runs `02_Image_Processing` (MediaPipe Multiclass at native 256x256)
  asynchronously so the main webcam display loop NEVER stalls waiting for segmentation.
- Main render thread runs `01_Computer_Vision` Pose + `04_Virtual_TryOn` TPS Warp + `03_AI_Models`
  GPU FP16 inference on every frame (~14-20 true end-to-end live FPS on Quadro T2000).

Controls inside the live window:
    [N] / [P] : Next / Previous garment (starts with Winter Long-Sleeve HD collection!)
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
import threading
import time
from pathlib import Path
from typing import Any

# keep laptop CPU & fans cool during live webcam inference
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


class _AsyncMaskWorker:
    """Runs 02_Image_Processing (MediaPipe Multiclass at native 256x256) asynchronously without stalling live FPS."""

    def __init__(self, target_size: int = 256) -> None:
        live_cfg = ip_mod.ImageProcessingConfig(
            target_width=target_size,
            target_height=target_size,
            denoise_method="none",
            enable_clahe=False,
        )
        self._pipe = ip_mod.ImageProcessingPipeline(config=live_cfg)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: tuple[Any, str] | None = None
        self._latest_masks: dict[str, Any] | None = None
        self._thread = threading.Thread(target=self._loop, name="ip-multiclass-worker", daemon=True)
        self._thread.start()

    def submit(self, cv_res: Any, clothing_type: str) -> None:
        with self._lock:
            self._pending = (cv_res, clothing_type)
        self._event.set()

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest_masks

    def run_sync(self, cv_res: Any, clothing_type: str) -> dict[str, Any]:
        out = self._pipe.process_cv_result(
            cv_res,
            segmentation_method="mediapipe",
            catalog_clothing_type=clothing_type,
        )
        with self._lock:
            self._latest_masks = out
        return out

    def _loop(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.05)
            self._event.clear()
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None or self._stop:
                continue
            cv_res, ctype = job
            try:
                out = self._pipe.process_cv_result(
                    cv_res,
                    segmentation_method="mediapipe",
                    catalog_clothing_type=ctype,
                )
                with self._lock:
                    self._latest_masks = out
            except Exception:
                pass

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)
        self._pipe.close()


class _MaskTemporalSmoother:
    """Temporal EMA stabilizer for async 02_IP masks so silhouette edges never flicker live."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(np.clip(alpha, 0.1, 1.0))
        self._state: dict[str, np.ndarray] = {}

    def smooth(self, name: str, mask_u8: np.ndarray) -> np.ndarray:
        cur = mask_u8.astype(np.float32)
        prev = self._state.get(name)
        if prev is None or prev.shape != cur.shape:
            self._state[name] = cur
            return mask_u8
        blended = self.alpha * cur + (1.0 - self.alpha) * prev
        self._state[name] = blended
        return np.where(blended >= 127.5, 255, 0).astype(np.uint8)


def _project_live_frame_with_masks(
    frame_rgb: np.ndarray,
    keypoints_dict: dict[str, Any],
    cached_ip: dict[str, Any] | None,
    work_size: int = 384,
    mask_smoother: _MaskTemporalSmoother | None = None,
) -> dict[str, Any]:
    """Attach the latest async 02_IP masks to the CURRENT live webcam frame with zero motion lag."""
    resized_frame, t_info = ip_mod.resize_with_padding(frame_rgb, (work_size, work_size))
    kp_resized = ip_mod.map_keypoints_to_resized(keypoints_dict, t_info, normalized=False)

    if cached_ip is None:
        empty = np.zeros((work_size, work_size), dtype=np.uint8)
        return {
            "processed_frame": resized_frame,
            "clothing_agnostic_image": resized_frame,
            "agnostic_mask": empty,
            "preserve_mask": empty,
            "person_mask": empty,
            "keypoints_resized": kp_resized,
            "transform_info": t_info,
        }

    def _rs_mask(key: str) -> np.ndarray:
        m = cached_ip.get(key)
        if m is None:
            return np.zeros((work_size, work_size), dtype=np.uint8)
        out = m if m.shape[:2] == (work_size, work_size) else cv2.resize(m, (work_size, work_size), interpolation=cv2.INTER_LINEAR)
        if mask_smoother is not None:
            out = mask_smoother.smooth(key, out)
        return out

    ag_mask = _rs_mask("agnostic_mask")
    pr_mask = _rs_mask("preserve_mask")
    pe_mask = _rs_mask("person_mask")
    ag_img = ip_mod.create_agnostic_image(resized_frame, ag_mask)

    cached_waist = cached_ip.get("waist_split_y")
    cached_src = cached_ip.get("agnostic_mask")
    if cached_waist is not None and cached_src is not None and cached_src.shape[0] > 0:
        scaled_waist = int(round(float(cached_waist) * (work_size / float(cached_src.shape[0]))))
    else:
        scaled_waist = cached_waist

    return {
        "processed_frame": resized_frame,
        "clothing_agnostic_image": ag_img,
        "agnostic_mask": ag_mask,
        "preserve_mask": pr_mask,
        "person_mask": pe_mask,
        "keypoints_resized": kp_resized,
        "transform_info": t_info,
        "garment_structure": cached_ip.get("garment_structure"),
        "active_target": cached_ip.get("active_target"),
        "waist_split_y": scaled_waist,
        "body_profile": cached_ip.get("body_profile", {}),
    }


def _build_panel(
    person_rgb: np.ndarray,
    agnostic_rgb: np.ndarray,
    output_rgb: np.ndarray,
    *,
    garment_label: str,
    mode_label: str,
    source_label: str,
    device_label: str,
    live_fps: float,
    ai_latency_ms: float,
    vram_mb: float,
    panel_size: int = 384,
) -> np.ndarray:
    """Compose a clean 3-panel BGR view with truthful Live FPS & AI latency HUD."""
    p1 = cv2.resize(person_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(agnostic_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(output_rgb, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
    body_bgr = cv2.cvtColor(cv2.hconcat([p1, p2, p3]), cv2.COLOR_RGB2BGR)

    header_h = 58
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
            (idx * panel_size + 12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (245, 248, 252),
            1,
            cv2.LINE_AA,
        )

    status = (
        f"Garment: {garment_label}   |   {device_label}   |   "
        f"Live: {live_fps:.1f} FPS   |   AI: {ai_latency_ms:.1f} ms   |   VRAM: {vram_mb:.1f} MB"
    )
    cv2.putText(
        header,
        status,
        (12, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (130, 235, 195),
        1,
        cv2.LINE_AA,
    )

    controls = "[N/P] Next/Prev  [G] Category (Tops/Pants/Boys/Girls)  [C] Webcam/Adult/Kids  [M] AI/Naive  [D] GPU/CPU  [S] Save  [Q] Quit"
    cv2.putText(
        footer,
        controls,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )
    return cv2.vconcat([header, body_bgr, footer])


def _load_demo_collections(prep: Any) -> list[tuple[str, list[Any]]]:
    """Organize HD Studio + Catalog collections for Men Tops, Men Pants, Boys, and Girls."""
    all_hd = prep.loader.list_items(hd_only=True)
    by_id = {g.product_id: g for g in all_hd}

    men_top_ids = ["HDM_W01", "HDM_W02", "HDM_W03", "HDM034", "HDM001", "HDM044", "HDM028"]
    men_tops = [by_id[i] for i in men_top_ids if i in by_id] + [
        g for g in all_hd if g.target_category == "Men" and g.clothing_type == "Tops" and g.product_id not in men_top_ids
    ][:4]

    men_pants = [g for g in all_hd if g.target_category == "Men" and g.clothing_type == "Bottoms"]
    if not men_pants:
        men_pants = prep.loader.list_items(target_category="Men", clothing_type="Bottoms", limit=4)

    boys_items = [g for g in all_hd if g.target_category == "Boys"]
    if not boys_items:
        boys_items = prep.loader.list_items(target_category="Boys", limit=6)

    girls_items = [g for g in all_hd if g.target_category == "Girls"]
    if not girls_items:
        girls_items = prep.loader.list_items(target_category="Girls", limit=6)

    collections = [
        ("Men Tops", men_tops),
        ("Men Pants", men_pants),
        ("Boys (Kids)", boys_items),
        ("Girls (Kids)", girls_items),
    ]
    return [(name, items) for name, items in collections if items]


def _find_kids_sample_image() -> np.ndarray | None:
    """Load full-body child studio sample photo if present in Dataset/Samples/."""
    cand = PROJECT_ROOT / "Dataset" / "Samples" / "sample_boy_fullbody.jpg"
    if cand.is_file():
        return cv2.imread(str(cand))
    return None


def run_interactive_demo(start_with_webcam: bool = True, self_test: bool = False) -> None:
    """Launch the smooth interactive 01_CV -> 02_IP (Async) -> 04_TryOn -> 03_AI_Models viewer."""
    prep = tryon_mod.GarmentPreparationPipeline(config=tryon_mod.TryOnConfig(tps_grid_stride=8))
    collections = _load_demo_collections(prep)
    if not collections:
        collections = [("All", prep.loader.list_items(limit=10))]

    col_idx = 0
    garment_idx = 0
    use_ai = True
    use_gpu = torch.cuda.is_available()

    adult_bgr = _find_demo_person_image()
    kids_bgr = _find_kids_sample_image()
    cam: CameraManager | None = None
    # source modes: "webcam" -> "adult_photo" -> "kids_photo" (if available)
    source_modes: list[str] = ["adult_photo"]
    if kids_bgr is not None:
        source_modes.append("kids_photo")

    if start_with_webcam and not self_test:
        try:
            cam = CameraManager(config=VisionConfig(camera_index=0, frame_width=640, frame_height=480))
            cam.open()
            ok, test_frame = cam.read_frame()
            if ok and test_frame is not None:
                source_modes.insert(0, "webcam")
                print("[OK] Laptop webcam opened! Articulated pose-following mode active.")
            else:
                cam.release()
                cam = None
        except Exception as exc:
            print(f"[INFO] Webcam unavailable ({exc}) - starting in Studio Photo mode.")
            if cam is not None:
                cam.release()
                cam = None
    src_idx = 0

    fp_live = FrameProcessor(config=VisionConfig(headless=True, static_image_mode=False, mirror_flip=True))
    fp_photo = FrameProcessor(
        config=VisionConfig(headless=True, static_image_mode=True, mirror_flip=False, smoothing_method="none")
    )
    ip_worker = _AsyncMaskWorker(target_size=256)
    mask_smoother = _MaskTemporalSmoother(alpha=0.35)
    ip_photo_pipe = ip_mod.ImageProcessingPipeline(config=ip_mod.DEFAULT_CONFIG)
    ai_gpu = ai_mod.TryOnRefinerVTONModel(device="auto")
    ai_cpu = ai_mod.TryOnRefinerVTONModel(device="cpu")

    win_name = "03_AI_Models - Live Virtual Try-On Demo (Mohamed Alaa)"
    print(f"[READY] Loaded collections: {', '.join(f'{n} ({len(it)})' for n, it in collections)}")

    photo_cv_cache: dict[str, Any] = {}
    photo_ip_cache: dict[tuple[str, str], dict[str, Any]] = {}
    last_live_ctype: str | None = None
    smoothed_fps = 14.0
    last_loop_t = time.perf_counter()

    try:
        while True:
            col_name, garments = collections[col_idx]
            cur_garment = garments[garment_idx % len(garments)]
            cur_src = source_modes[src_idx % len(source_modes)]
            use_webcam = cur_src == "webcam" and cam is not None

            if use_webcam:
                ok, raw_bgr = cam.read_frame()
                if not ok or raw_bgr is None:
                    src_idx = (src_idx + 1) % len(source_modes)
                    continue
                cv_res = fp_live.process_frame(raw_bgr)
                frame_rgb, kp_dict = cv_res.to_handoff_tuple()
                # reset masks immediately when switching between Tops and Bottoms
                if ip_worker.get_latest() is None or last_live_ctype != cur_garment.clothing_type:
                    mask_smoother = _MaskTemporalSmoother(alpha=0.35)
                    prep.aligner.reset_temporal_state()
                    ip_worker.run_sync(cv_res, cur_garment.clothing_type)
                    last_live_ctype = cur_garment.clothing_type
                else:
                    ip_worker.submit(cv_res, cur_garment.clothing_type)

                ip_out = _project_live_frame_with_masks(
                    frame_rgb,
                    kp_dict,
                    ip_worker.get_latest(),
                    work_size=384,
                    mask_smoother=mask_smoother,
                )
                src_label = "Webcam Live"
            else:
                photo_bgr = kids_bgr if (cur_src == "kids_photo" and kids_bgr is not None) else adult_bgr
                if cur_src not in photo_cv_cache:
                    photo_cv_cache[cur_src] = fp_photo.process_frame(photo_bgr)
                cv_res = photo_cv_cache[cur_src]
                ip_key = (cur_src, cur_garment.clothing_type)
                if ip_key not in photo_ip_cache:
                    photo_ip_cache[ip_key] = ip_photo_pipe.process_cv_result(
                        cv_res,
                        segmentation_method="mediapipe",
                        catalog_clothing_type=cur_garment.clothing_type,
                    )
                ip_out = photo_ip_cache[ip_key]
                src_label = "Kids Photo" if cur_src == "kids_photo" else "Adult Photo"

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
                ai_ms = res.latency_ms
                vram_mb = res.peak_vram_mb
            else:
                t0 = time.perf_counter()
                out_rgb = _build_naive_overlay_baseline(req)
                ai_ms = (time.perf_counter() - t0) * 1000.0
                mode_label = "Naive Paste Baseline"
                dev_label = "CPU (No AI)"
                vram_mb = 0.0

            now_t = time.perf_counter()
            dt = max(now_t - last_loop_t, 1e-4)
            last_loop_t = now_t
            smoothed_fps = 0.25 * (1.0 / dt) + 0.75 * smoothed_fps

            canvas = _build_panel(
                req.person_image,
                req.agnostic_image,
                out_rgb,
                garment_label=f"[{col_name}] {cur_garment.product_id} ({cur_garment.clothing_type})",
                mode_label=mode_label,
                source_label=src_label,
                device_label=dev_label,
                live_fps=smoothed_fps if use_webcam else (1000.0 / max(ai_ms, 1.0)),
                ai_latency_ms=ai_ms,
                vram_mb=vram_mb,
            )

            if self_test:
                print(
                    f"[SELF-TEST OK] canvas={canvas.shape} garment={cur_garment.product_id} "
                    f"({cur_garment.product_name}) engine={dev_label} ai={ai_ms:.1f}ms vram={vram_mb:.1f}MB"
                )
                return

            cv2.imshow(win_name, canvas)
            wait_ms = 1 if use_webcam else 60
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("n"), ord("N"), 83):
                garment_idx = (garment_idx + 1) % len(garments)
                prep.aligner.reset_temporal_state()
            elif key in (ord("p"), ord("P"), 81):
                garment_idx = (garment_idx - 1) % len(garments)
                prep.aligner.reset_temporal_state()
            elif key in (ord("g"), ord("G")):
                col_idx = (col_idx + 1) % len(collections)
                garment_idx = 0
                prep.aligner.reset_temporal_state()
            elif key in (ord("m"), ord("M")):
                use_ai = not use_ai
            elif key in (ord("d"), ord("D")):
                if torch.cuda.is_available():
                    use_gpu = not use_gpu
            elif key in (ord("c"), ord("C")):
                src_idx = (src_idx + 1) % len(source_modes)
                prep.aligner.reset_temporal_state()
            elif key in (ord("s"), ord("S")):
                out_dir = MODULE_DIR / "experiments"
                out_dir.mkdir(parents=True, exist_ok=True)
                save_path = out_dir / f"live_snapshot_{cur_garment.product_id}.png"
                cv2.imwrite(str(save_path), canvas)
                print(f"[SAVED] Snapshot written to: {save_path}")

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if not self_test:
            cv2.destroyAllWindows()
        if cam is not None:
            cam.release()
        fp_live.close()
        fp_photo.close()
        ip_worker.close()
        ip_photo_pipe.close()
        ai_gpu.unload()
        ai_cpu.unload()


if __name__ == "__main__":
    is_self_test = "--self-test" in sys.argv
    start_photo = "--photo" in sys.argv
    run_interactive_demo(start_with_webcam=not start_photo, self_test=is_self_test)
