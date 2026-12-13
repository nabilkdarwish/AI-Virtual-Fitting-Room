"""Scientific evaluation & visual comparison script for ELE 261 deliverables.

Evaluates on real sample images in Dataset/Samples/ (or synthetic fallbacks):
1. Preprocessing Baseline (Gaussian + HistEq) vs Proposed (Bilateral + CLAHE): PSNR & SSIM
2. Segmentation Baselines (Otsu, GrabCut) vs Proposed (MediaPipe Binary / Multiclass + Morphology):
   Warm per-frame latency (ms), FPS, and IoU / Dice / Accuracy when ground-truth masks exist.
3. Saves comparison figures and CSV/JSON reports into 02_Image_Processing/experiments/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
EXPERIMENTS_DIR = MODULE_DIR / "experiments"
SAMPLES_DIR = PROJECT_ROOT / "Dataset" / "Samples"
MASKS_DIR = SAMPLES_DIR / "masks"

if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from human_segmentation import HumanSegmenter  # noqa: E402
from image_enhancement import refine_mask_morphology  # noqa: E402
from image_processing_config import DEFAULT_CONFIG  # noqa: E402
from mask_generation import ImageProcessingPipeline  # noqa: E402
from preprocessing import adjust_lighting_and_contrast, denoise_image, resize_with_padding  # noqa: E402


def compute_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute IoU, Dice Score, and Pixel Accuracy between binary masks."""
    pred = pred_mask >= 128
    gt = gt_mask >= 128
    intersection = float(np.logical_and(pred, gt).sum())
    union = float(np.logical_or(pred, gt).sum())
    pred_sum = float(pred.sum())
    gt_sum = float(gt.sum())

    iou = intersection / union if union > 0 else 1.0
    dice = (2.0 * intersection) / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
    accuracy = float((pred == gt).mean())
    return {"iou": iou, "dice": dice, "accuracy": accuracy}


def _load_real_samples() -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """Load real RGB person images (and optional GT masks) from Dataset/Samples/."""
    real_files = sorted(
        [p for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    loaded: list[tuple[str, np.ndarray, np.ndarray | None]] = []
    for img_path in real_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized, _ = resize_with_padding(rgb, (DEFAULT_CONFIG.target_width, DEFAULT_CONFIG.target_height))

        gt_mask: np.ndarray | None = None
        gt_path = MASKS_DIR / f"{img_path.stem}.png"
        if gt_path.is_file():
            raw_gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if raw_gt is not None:
                gt_rgb, _ = resize_with_padding(
                    cv2.cvtColor(raw_gt, cv2.COLOR_GRAY2RGB),
                    (DEFAULT_CONFIG.target_width, DEFAULT_CONFIG.target_height),
                )
                gt_mask = (gt_rgb[:, :, 0] >= 128).astype(np.uint8) * 255

        loaded.append((img_path.stem, resized, gt_mask))
    return loaded


def _generate_synthetic_fallback() -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """Generate a synthetic scene only if Dataset/Samples/ has no images."""
    h, w = DEFAULT_CONFIG.target_height, DEFAULT_CONFIG.target_width
    cx = w // 2
    img = np.full((h, w, 3), (215, 220, 225), dtype=np.uint8)
    gt = np.zeros((h, w), dtype=np.uint8)
    for fn, args in [
        (cv2.circle, ((cx, 105), 40, (220, 168, 134), -1)),
        (cv2.rectangle, ((cx - 75, 170), (cx + 75, 340), (40, 100, 195), -1)),
    ]:
        fn(img, *args)
        gt_args = list(args)
        gt_args[-2] = 255
        fn(gt, *gt_args)
    return [("synthetic_fallback", img, gt)]


def evaluate_preprocessing(samples: list[tuple[str, np.ndarray, np.ndarray | None]]) -> dict[str, dict[str, float]]:
    """Compare Baseline (Gaussian + HistEq) vs Proposed (Bilateral + CLAHE) on noisy low-light inputs."""
    rng = np.random.default_rng(2026)
    baseline_psnr, baseline_ssim = [], []
    proposed_psnr, proposed_ssim = [], []

    for _, clean, _ in samples:
        noise = rng.normal(0.0, 10.0, size=clean.shape)
        degraded = np.clip(clean.astype(np.float32) * 0.85 + noise, 0, 255).astype(np.uint8)

        base_out = adjust_lighting_and_contrast(
            denoise_image(degraded, method="gaussian"),
            use_global_hist_eq=True,
        )
        prop_out = adjust_lighting_and_contrast(
            denoise_image(degraded, method="bilateral"),
            use_global_hist_eq=False,
        )

        baseline_psnr.append(float(psnr(clean, base_out, data_range=255)))
        baseline_ssim.append(float(ssim(clean, base_out, channel_axis=2, data_range=255)))
        proposed_psnr.append(float(psnr(clean, prop_out, data_range=255)))
        proposed_ssim.append(float(ssim(clean, prop_out, channel_axis=2, data_range=255)))

    return {
        "Baseline (Gaussian + HistEq)": {
            "psnr": round(float(np.mean(baseline_psnr)), 3),
            "ssim": round(float(np.mean(baseline_ssim)), 4),
        },
        "Proposed (Bilateral + CLAHE)": {
            "psnr": round(float(np.mean(proposed_psnr)), 3),
            "ssim": round(float(np.mean(proposed_ssim)), 4),
        },
    }


def evaluate_segmentation(samples: list[tuple[str, np.ndarray, np.ndarray | None]]) -> dict[str, dict[str, float]]:
    """Benchmark segmentation latency/FPS and optional GT accuracy across methods (after warmup)."""
    segmenter = HumanSegmenter(config=DEFAULT_CONFIG)
    methods = [
        ("Baseline (Otsu)", "otsu", False),
        ("Baseline (GrabCut)", "grabcut", False),
        ("MediaPipe Binary (Fast)", "mediapipe_binary", True),
        ("Proposed (MediaPipe Multiclass + Morph)", "mediapipe", True),
    ]
    summary: dict[str, dict[str, float]] = {}

    try:
        # Warm up neural models once so per-frame timing reflects steady-state video inference
        warmup_img = samples[0][1]
        for _, method_key, _ in methods:
            segmenter.segment(warmup_img, method=method_key)

        for label, method_key, use_refine in methods:
            times, fg_ratios, ious, dices, accs = [], [], [], [], []
            for _, image, gt_mask in samples:
                t0 = time.perf_counter()
                res = segmenter.segment(image, method=method_key)
                mask = refine_mask_morphology(res.person_mask) if use_refine else res.person_mask
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                times.append(elapsed_ms)
                fg_ratios.append(float(np.count_nonzero(mask)) / float(mask.size))
                if gt_mask is not None:
                    m = compute_mask_metrics(mask, gt_mask)
                    ious.append(m["iou"])
                    dices.append(m["dice"])
                    accs.append(m["accuracy"])

            mean_ms = float(np.mean(times))
            entry: dict[str, float] = {
                "warm_latency_ms": round(mean_ms, 2),
                "approx_fps": round(1000.0 / max(mean_ms, 1e-3), 1),
                "mean_fg_ratio": round(float(np.mean(fg_ratios)), 4),
            }
            if ious:
                entry["iou"] = round(float(np.mean(ious)), 4)
                entry["dice"] = round(float(np.mean(dices)), 4)
                entry["accuracy"] = round(float(np.mean(accs)), 4)
            summary[label] = entry
    finally:
        segmenter.close()
    return summary


def save_visual_outputs(
    samples: list[tuple[str, np.ndarray, np.ndarray | None]],
    prep_summary: dict[str, dict[str, float]],
    seg_summary: dict[str, dict[str, float]],
) -> None:
    """Save side-by-side comparison grid, multi-mask showcase, and benchmark charts."""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = ImageProcessingPipeline(config=DEFAULT_CONFIG)

    try:
        # Showcase studio one-piece/two-piece and real-world samples if present
        by_name = {s[0]: s for s in samples}
        preferred = [
            "female_sample_1",
            "female_sample_2",
            "male_sample_1",
            "male_sample_2",
        ]
        shown = [by_name[n] for n in preferred if n in by_name]
        if len(shown) < 4:
            for s in samples:
                if s[0] not in {x[0] for x in shown}:
                    shown.append(s)
                if len(shown) >= 4:
                    break

        n_rows = len(shown)
        fig, axes = plt.subplots(n_rows, 7, figsize=(21, 3.2 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        col_titles = [
            "Original (Resized)",
            "Baseline\n(GrabCut)",
            "Proposed\nPerson Mask",
            "Preserve Mask\n(Skin/Face/Shoes)",
            "Upper Cloth\nMask",
            "Lower Cloth\nMask",
            "Active Agnostic\n(1-Piece=Full)",
        ]
        showcase_rows: list[tuple[str, dict]] = []
        for r_idx, (name, img, _) in enumerate(shown):
            grab_res = pipeline.segmenter.segment(img, method="grabcut")
            out = pipeline.process_frame(img)
            showcase_rows.append((name, out))
            panels = [
                img,
                grab_res.person_mask,
                out["person_mask"],
                out["preserve_mask"],
                out["upper_clothing_mask"],
                out["lower_clothing_mask"],
                out["clothing_agnostic_image"],
            ]
            for c_idx, panel in enumerate(panels):
                ax = axes[r_idx, c_idx]
                ax.imshow(panel, cmap="gray" if panel.ndim == 2 else None)
                if r_idx == 0:
                    ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(f"{name}\n({out['garment_structure']})", fontsize=8.5)
                ax.axis("off")

        plt.tight_layout()
        plt.savefig(EXPERIMENTS_DIR / "comparison_grid.png", dpi=180)
        plt.close(fig)

        # Multi-mask activation showcase (Original | Upper | Lower | Full Outfit)
        fig_m, axes_m = plt.subplots(n_rows, 4, figsize=(13, 3.3 * n_rows))
        if n_rows == 1:
            axes_m = np.expand_dims(axes_m, axis=0)
        m_titles = [
            "Original",
            "Upper Activated\n(One-Piece -> Full)",
            "Lower Activated\n(One-Piece -> Full)",
            "Full Mask Mode\n(One-Piece Only; Off for 2-Piece)",
        ]
        for r_idx, (name, out) in enumerate(showcase_rows):
            m_panels = [
                out["processed_frame"],
                out["upper_agnostic_image"],
                out["lower_agnostic_image"],
                out["full_agnostic_image"],
            ]
            for c_idx, panel in enumerate(m_panels):
                ax = axes_m[r_idx, c_idx]
                ax.imshow(panel)
                if r_idx == 0:
                    ax.set_title(m_titles[c_idx], fontsize=10, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(f"{name}\n[{out['garment_structure']}]", fontsize=9)
                ax.axis("off")
        plt.tight_layout()
        plt.savefig(EXPERIMENTS_DIR / "multimask_showcase.png", dpi=180)
        plt.close(fig_m)

        # Charts: Preprocessing quality + Warm inference speed
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))

        prep_labels = list(prep_summary.keys())
        psnr_vals = [prep_summary[k]["psnr"] for k in prep_labels]
        ssim_vals = [prep_summary[k]["ssim"] * 30.0 for k in prep_labels]
        x1 = np.arange(len(prep_labels))
        ax1.bar(x1 - 0.18, psnr_vals, width=0.35, label="PSNR (dB)")
        ax1.bar(x1 + 0.18, ssim_vals, width=0.35, label="SSIM x 30")
        ax1.set_xticks(x1)
        ax1.set_xticklabels(["Baseline\n(Gaussian+HistEq)", "Proposed\n(Bilateral+CLAHE)"])
        ax1.set_title("Preprocessing Quality (PSNR & SSIM)")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.3)

        seg_labels = list(seg_summary.keys())
        lat_vals = [seg_summary[k]["warm_latency_ms"] for k in seg_labels]
        x2 = np.arange(len(seg_labels))
        bars = ax2.bar(x2, lat_vals, width=0.5)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(["Otsu", "GrabCut", "MediaPipe\nBinary", "MediaPipe\nMulticlass"])
        ax2.set_ylabel("Warm Latency (ms / frame, lower is faster)")
        ax2.set_title("CPU Per-Frame Latency Comparison")
        ax2.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, lat_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val:.1f} ms", ha="center", fontsize=8)

        plt.tight_layout()
        plt.savefig(EXPERIMENTS_DIR / "metrics_chart.png", dpi=180)
        plt.close(fig)
    finally:
        pipeline.close()


def main() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    samples = _load_real_samples()
    source_note = "Dataset/Samples"
    if not samples:
        samples = _generate_synthetic_fallback()
        source_note = "synthetic_fallback"

    prep_summary = evaluate_preprocessing(samples)
    seg_summary = evaluate_segmentation(samples)
    save_visual_outputs(samples, prep_summary, seg_summary)

    report = {
        "sample_source": source_note,
        "sample_count": len(samples),
        "preprocessing": prep_summary,
        "segmentation": seg_summary,
    }
    (EXPERIMENTS_DIR / "metrics_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    with (EXPERIMENTS_DIR / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Stage", "Method", "Metric", "Value"])
        for method, vals in prep_summary.items():
            for k, v in vals.items():
                writer.writerow(["Preprocessing", method, k, v])
        for method, vals in seg_summary.items():
            for k, v in vals.items():
                writer.writerow(["Segmentation", method, k, v])

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
