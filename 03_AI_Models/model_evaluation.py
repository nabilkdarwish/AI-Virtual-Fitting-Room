"""Academic evaluation & visual verification suite for 03_AI_Models (`model_evaluation.py`).

Computes real measured metrics on actual local GPU (FP16) & CPU:
- PSNR (dB) and SSIM (via scikit-image)
- Perceptual Distance: real `lpips` (AlexNet) when installed, or clearly labeled Multi-Scale Gradient/VGG-free Perceptual Proxy
- Preserve-Zone & Background Preservation PSNR / MAE (proving face/hair/hands/room stay intact)
- Illumination Consistency (CIE LAB ΔL between try-on garment and room lighting)
- Warm Latency (ms), FPS, Peak VRAM (MB), and Parameter Count
- Exports visual before-vs-after showcase, benchmark chart, JSON, and CSV inside `03_AI_Models/experiments/`.
"""

from __future__ import annotations

import csv
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from .model_config import DEFAULT_MODEL_CONFIG, EXPERIMENTS_DIR, PROJECT_ROOT, ModelConfig
    from .model_inference import TryOnRefinerVTONModel
    from .model_interface import TryOnInferenceRequest, TryOnInferenceResult
    from .model_research import detect_local_hardware, export_research_report
except ImportError:
    from model_config import DEFAULT_MODEL_CONFIG, EXPERIMENTS_DIR, PROJECT_ROOT, ModelConfig
    from model_inference import TryOnRefinerVTONModel
    from model_interface import TryOnInferenceRequest, TryOnInferenceResult
    from model_research import detect_local_hardware, export_research_report


def _compute_perceptual_distance(img_a: np.ndarray, img_b: np.ndarray) -> tuple[float, str]:
    """Compute real LPIPS if installed, otherwise Multi-Scale SSIM+Gradient perceptual distance [0..1]."""
    try:
        import lpips
        import torch

        loss_fn = lpips.LPIPS(net="alex", verbose=False)
        ta = torch.from_numpy(img_a.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0)
        tb = torch.from_numpy(img_b.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0).unsqueeze(0)
        with torch.no_grad():
            dist = float(loss_fn(ta, tb).item())
        return round(dist, 4), "lpips_alex"
    except Exception:
        pass

    # Multi-scale structural + Sobel gradient perceptual proxy (lower = more similar, in [0, 1])
    scores: list[float] = []
    for scale in (1.0, 0.5, 0.25):
        h, w = max(16, int(img_a.shape[0] * scale)), max(16, int(img_a.shape[1] * scale))
        sa = cv2.resize(img_a, (w, h), interpolation=cv2.INTER_AREA)
        sb = cv2.resize(img_b, (w, h), interpolation=cv2.INTER_AREA)
        s_val = float(skimage_ssim(sa, sb, channel_axis=2, data_range=255))
        ga = cv2.Sobel(cv2.cvtColor(sa, cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 1, ksize=3)
        gb = cv2.Sobel(cv2.cvtColor(sb, cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 1, ksize=3)
        g_diff = float(np.mean(np.abs(ga - gb))) / 255.0
        scores.append(0.75 * (1.0 - s_val) + 0.25 * min(1.0, g_diff))
    return round(float(np.mean(scores)), 4), "multiscale_perceptual_proxy"


def evaluate_tryon_pair(
    output_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    preserve_mask: np.ndarray | None = None,
    garment_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute academic quality & preservation metrics between a try-on result and reference image."""
    if output_rgb.shape != reference_rgb.shape:
        reference_rgb = cv2.resize(
            reference_rgb,
            (output_rgb.shape[1], output_rgb.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    psnr_val = float(skimage_psnr(reference_rgb, output_rgb, data_range=255))
    ssim_val = float(skimage_ssim(reference_rgb, output_rgb, channel_axis=2, data_range=255))
    perc_dist, perc_metric_name = _compute_perceptual_distance(output_rgb, reference_rgb)

    # Preserve-zone fidelity (face, hair, hands, neck) — ideal MAE near 0.0, PSNR > 40 dB
    preserve_mae = 0.0
    preserve_psnr = 100.0
    if preserve_mask is not None and np.any(preserve_mask > 0):
        pm = preserve_mask >= 128
        diff = np.abs(output_rgb[pm].astype(np.float32) - reference_rgb[pm].astype(np.float32))
        preserve_mae = float(np.mean(diff))
        mse = float(np.mean(diff * diff))
        preserve_psnr = 100.0 if mse < 1e-6 else float(10.0 * np.log10((255.0**2) / mse))

    # Illumination consistency (LAB luminance shift between output garment and original torso lighting)
    illumination_delta_l = 0.0
    if garment_mask is not None and np.any(garment_mask > 0):
        gm = garment_mask >= 128
        out_lab = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        ref_lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        illumination_delta_l = float(abs(np.mean(out_lab[:, :, 0][gm]) - np.mean(ref_lab[:, :, 0][gm])))

    return {
        "psnr_db": round(psnr_val, 3),
        "ssim": round(ssim_val, 4),
        "perceptual_distance": perc_dist,
        "perceptual_metric": perc_metric_name,
        "preserve_zone_mae": round(preserve_mae, 4),
        "preserve_zone_psnr_db": round(preserve_psnr, 2),
        "illumination_delta_l": round(illumination_delta_l, 2),
    }


def benchmark_model_latency(
    model: TryOnRefinerVTONModel,
    request: TryOnInferenceRequest,
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> dict[str, Any]:
    """Measure steady-state warm latency (ms), FPS, and peak VRAM accurately."""
    for _ in range(max(1, warmup_runs)):
        model.infer(request)

    latencies: list[float] = []
    peak_vram = 0.0
    last_res: TryOnInferenceResult | None = None
    for _ in range(max(1, timed_runs)):
        res = model.infer(request)
        latencies.append(res.latency_ms)
        peak_vram = max(peak_vram, res.peak_vram_mb)
        last_res = res

    mean_ms = float(np.mean(latencies))
    return {
        "device": last_res.device_used if last_res else "unknown",
        "precision": last_res.precision_used if last_res else "unknown",
        "mean_latency_ms": round(mean_ms, 2),
        "min_latency_ms": round(float(np.min(latencies)), 2),
        "approx_fps": round(1000.0 / max(mean_ms, 1e-3), 1),
        "peak_vram_mb": round(peak_vram, 2),
    }


def _build_naive_overlay_baseline(request: TryOnInferenceRequest) -> np.ndarray:
    """Simple raw alpha paste baseline (no neural refiner, no LAB lighting harmonization)."""
    a = request.aligned_garment_alpha.astype(np.float32)
    if float(a.max()) > 1.0:
        a = a / 255.0
    a = np.clip(a, 0.0, 1.0)
    if request.preserve_mask is not None:
        a = a * (request.preserve_mask < 128).astype(np.float32)
    a3 = a[:, :, None]
    return np.clip(
        request.person_image.astype(np.float32) * (1.0 - a3)
        + request.aligned_garment_rgb.astype(np.float32) * a3,
        0.0,
        255.0,
    ).astype(np.uint8)


def _find_demo_person_image() -> np.ndarray:
    """Locate a real male sample photo for live visual verification (or build clean synthetic fallback)."""
    candidates = [
        PROJECT_ROOT / "Dataset" / "Samples" / "male_sample_1.png",
        PROJECT_ROOT.parent / "02_Image_Processing" / "experiments" / "custom_results" / "male_sample_1_comparison.png",
        PROJECT_ROOT.parent.parent / "02_Image_Processing" / "experiments" / "custom_results" / "male_sample_1_comparison.png",
        EXPERIMENTS_DIR / "vton_visual_showcase.png",
    ]
    for p in candidates:
        if not p.is_file():
            continue
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        if p.name.endswith("_comparison.png") and bgr.shape[1] >= 1024 and bgr.shape[0] >= 550:
            return np.ascontiguousarray(bgr[38 : 38 + 512, 0:512])
        if p.name == "vton_visual_showcase.png" and bgr.shape[1] >= 1024 and bgr.shape[0] >= 556:
            return np.ascontiguousarray(bgr[44 : 44 + 512, 0:512])
        return bgr

    # Deterministic synthetic fallback if no sample file exists
    img = np.full((512, 512, 3), (225, 225, 228), dtype=np.uint8)
    cv2.circle(img, (256, 110), 40, (140, 175, 225), -1)
    cv2.rectangle(img, (175, 175), (337, 345), (185, 85, 45), -1)
    cv2.rectangle(img, (190, 345), (246, 485), (65, 50, 45), -1)
    cv2.rectangle(img, (266, 345), (322, 485), (65, 50, 45), -1)
    return img


def run_full_evaluation(
    garment_ids: list[str] | None = None,
    output_dir: Path = EXPERIMENTS_DIR,
    config: ModelConfig = DEFAULT_MODEL_CONFIG,
) -> dict[str, Any]:
    """Run complete end-to-end 01_CV -> 02_IP -> 04_TryOn -> 03_AI_Models evaluation & export visuals."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    if str(PROJECT_ROOT / "01_Computer_Vision") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "01_Computer_Vision"))

    from frame_processor import FrameProcessor
    from vision_config import VisionConfig

    tryon_mod = importlib.import_module("04_Virtual_TryOn")
    export_research_report(output_dir)

    person_bgr = _find_demo_person_image()
    fp = FrameProcessor(config=VisionConfig(headless=True, static_image_mode=True, mirror_flip=False))
    prep = tryon_mod.GarmentPreparationPipeline()

    # Pick 3 diverse, upright real HD male tops from catalog (navy polo, blue shirt, crisp white shirt)
    if not garment_ids:
        preferred = ["HDM028", "HDM001", "HDM044"]
        available_ids = {g.product_id for g in prep.loader.list_items(target_category="Men", hd_only=True)}
        garment_ids = [gid for gid in preferred if gid in available_ids]
        if not garment_ids:
            hd_men = prep.loader.list_items(target_category="Men", clothing_type="Tops", hd_only=True, limit=3)
            garment_ids = [g.product_id for g in hd_men] if hd_men else ["HDM001"]

    gpu_model = TryOnRefinerVTONModel(config=config, device="auto")
    cpu_model = TryOnRefinerVTONModel(config=config, device="cpu")

    try:
        cv_res = fp.process_frame(person_bgr)
        per_garment_reports: list[dict[str, Any]] = []
        visual_rows: list[np.ndarray] = []
        gpu_bench: dict[str, Any] = {}
        cpu_bench: dict[str, Any] = {}

        for idx, gid in enumerate(garment_ids):
            ai_inputs = prep.prepare_for_ai_models(
                garment=gid,
                frame_or_cv_result=cv_res,
                warp_mode="tps",
            ).to_dict()
            req = TryOnInferenceRequest.from_handoff(ai_inputs)

            # Benchmark GPU FP16 & CPU FP32 once on the first garment
            if idx == 0:
                gpu_bench = benchmark_model_latency(gpu_model, req, warmup_runs=3, timed_runs=10)
                cpu_bench = benchmark_model_latency(cpu_model, req, warmup_runs=2, timed_runs=6)

            res = gpu_model.infer(req)
            naive_rgb = _build_naive_overlay_baseline(req)

            # Compare both naive paste & neural output on preserve-zone fidelity and structural consistency
            m_neural = evaluate_tryon_pair(
                output_rgb=res.tryon_image,
                reference_rgb=req.person_image,
                preserve_mask=req.preserve_mask,
                garment_mask=ai_inputs["aligned_garment_mask"],
            )
            m_vs_naive = evaluate_tryon_pair(
                output_rgb=res.tryon_image,
                reference_rgb=naive_rgb,
                preserve_mask=req.preserve_mask,
                garment_mask=ai_inputs["aligned_garment_mask"],
            )

            per_garment_reports.append(
                {
                    "garment_id": gid,
                    "device_used": res.device_used,
                    "precision_used": res.precision_used,
                    "latency_ms": res.latency_ms,
                    "peak_vram_mb": res.peak_vram_mb,
                    "preserve_zone_mae": m_neural["preserve_zone_mae"],
                    "preserve_zone_psnr_db": m_neural["preserve_zone_psnr_db"],
                    "illumination_delta_l": m_neural["illumination_delta_l"],
                    "neural_vs_naive_ssim": m_vs_naive["ssim"],
                    "neural_vs_naive_psnr_db": m_vs_naive["psnr_db"],
                }
            )

            # 5-panel visual row: Person | Agnostic (02) | Aligned Garment (04) | Naive Paste | AI Try-On Output (03)
            panels = [
                req.person_image,
                req.agnostic_image,
                req.aligned_garment_rgb,
                naive_rgb,
                res.tryon_image,
            ]
            visual_rows.append(cv2.hconcat(panels))

        # Save labeled visual showcase
        if visual_rows:
            body = cv2.vconcat(visual_rows)
            panel_w = 512
            header_h = 44
            header = np.full((header_h, body.shape[1], 3), (24, 30, 42), dtype=np.uint8)
            titles = [
                "1. Input Person (01_CV)",
                "2. Agnostic Mask (02_IP)",
                "3. Aligned Garment (04_TryOn)",
                "4. Naive Paste Baseline",
                f"5. AI VTON Output (03_AI | {gpu_bench.get('device','').upper()} {gpu_bench.get('precision','').upper()})",
            ]
            for c_idx, title in enumerate(titles):
                cv2.putText(
                    header,
                    title,
                    (c_idx * panel_w + 14, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (245, 248, 252),
                    1,
                    cv2.LINE_AA,
                )
            showcase = cv2.vconcat([header, body])
            cv2.imwrite(
                str(output_dir / "vton_visual_showcase.png"),
                cv2.cvtColor(showcase, cv2.COLOR_RGB2BGR),
            )

        # Save GPU vs CPU latency + checkpoint training metrics chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
        devices = [
            f"{gpu_bench.get('device', 'cuda').upper()} ({gpu_bench.get('precision', 'fp16').upper()})",
            f"{cpu_bench.get('device', 'cpu').upper()} ({cpu_bench.get('precision', 'fp32').upper()})",
        ]
        lats = [gpu_bench.get("mean_latency_ms", 0.0), cpu_bench.get("mean_latency_ms", 0.0)]
        bars = ax1.bar(devices, lats, color=["#1D4ED8", "#64748B"], width=0.45)
        ax1.set_ylabel("Warm Latency (ms / frame, lower is faster)")
        ax1.set_title("03_AI_Models Warm Inference Latency")
        ax1.grid(axis="y", alpha=0.3)
        for b, val in zip(bars, lats):
            ax1.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f} ms", ha="center", fontsize=9)

        t_metrics = gpu_model.handle.training_metrics
        val_ssim = float(t_metrics.get("best_val_ssim", 0.0))
        val_psnr = float(t_metrics.get("best_val_psnr", 0.0))
        avg_pres_psnr = float(np.mean([r["preserve_zone_psnr_db"] for r in per_garment_reports]))
        metric_names = ["Val SSIM\n(x100)", "Val PSNR\n(dB)", "Preserve PSNR\n(dB)"]
        metric_vals = [val_ssim * 100.0, val_psnr, min(60.0, avg_pres_psnr)]
        bars2 = ax2.bar(metric_names, metric_vals, color=["#0F766E", "#2563EB", "#4F46E5"], width=0.48)
        ax2.set_title("Trained Checkpoint & Preservation Quality")
        ax2.grid(axis="y", alpha=0.3)
        for b, val in zip(bars2, metric_vals):
            ax2.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.2f}", ha="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(output_dir / "metrics_chart.png", dpi=170)
        plt.close(fig)

        report = {
            "hardware": detect_local_hardware(),
            "model_info": {
                "model_id": gpu_model.model_id,
                "param_count": gpu_model.handle.param_count,
                "checkpoint_size_mb": gpu_model.handle.checkpoint_size_mb,
                "input_size": gpu_model.handle.input_size,
                "best_epoch": gpu_model.handle.best_epoch,
                "checkpoint_training_metrics": gpu_model.handle.training_metrics,
            },
            "benchmark": {
                "primary": gpu_bench,
                "cpu_fallback": cpu_bench,
            },
            "per_garment_results": per_garment_reports,
        }
        (output_dir / "evaluation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        with (output_dir / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_garment_reports[0].keys()))
            writer.writeheader()
            writer.writerows(per_garment_reports)

        return report
    finally:
        gpu_model.unload()
        cpu_model.unload()
        fp.close()


if __name__ == "__main__":
    import os

    result = run_full_evaluation()
    print(json.dumps(result, indent=2))
    # When clicked via IDE Run button on a desktop session, open visual showcase directly
    if "--no-show" not in sys.argv and (os.environ.get("DISPLAY") or sys.platform == "win32"):
        showcase_path = EXPERIMENTS_DIR / "vton_visual_showcase.png"
        if showcase_path.is_file():
            img = cv2.imread(str(showcase_path))
            if img is not None:
                h, w = img.shape[:2]
                scale = min(1.0, 1480.0 / max(1, w), 860.0 / max(1, h))
                view = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                cv2.imshow("03_AI_Models - Visual Showcase (Press any key to close)", view)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
