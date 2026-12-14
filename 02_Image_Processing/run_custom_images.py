"""Batch CLI runner to test 02_Image_Processing on any folder of saved user images.

Usage example:
    python 02_Image_Processing/run_custom_images.py --input-dir "C:\\path\\to\\images"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from image_processing_config import DEFAULT_CONFIG  # noqa: E402
from mask_generation import ImageProcessingPipeline  # noqa: E402

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_image_files(
    input_path: Path,
    recursive: bool = False,
    limit: int | None = None,
    exclude_dir: Path | None = None,
) -> list[Path]:
    """Collect supported image files from a folder or single-file path."""
    resolved_input = input_path.resolve()
    if resolved_input.is_file():
        return [resolved_input] if resolved_input.suffix.lower() in SUPPORTED_EXTENSIONS else []
    if not resolved_input.is_dir():
        return []

    resolved_exclude = exclude_dir.resolve() if exclude_dir is not None else None
    candidates = resolved_input.rglob("*") if recursive else resolved_input.iterdir()
    files: list[Path] = []
    for path in sorted(candidates):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if resolved_exclude is not None and resolved_exclude in path.resolve().parents:
            continue
        files.append(path)
        if limit is not None and len(files) >= limit:
            break
    return files


def read_image_rgb(path: Path) -> np.ndarray | None:
    """Read an image file (including non-ASCII paths on Windows) as RGB uint8."""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if raw.size == 0:
        return None
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_png(path: Path, image: np.ndarray, is_rgb: bool = False) -> bool:
    """Write an RGB or grayscale numpy array to PNG supporting Unicode Windows paths."""
    payload = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if is_rgb and image.ndim == 3 else image
    ok, buf = cv2.imencode(".png", payload)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def _unique_output_stem(img_path: Path, input_root: Path, used_stems: set[str]) -> str:
    """Build a collision-free filename stem when scanning nested directories."""
    if input_root.is_dir():
        try:
            rel_no_ext = img_path.resolve().relative_to(input_root.resolve()).with_suffix("")
            base = "_".join(rel_no_ext.parts)
        except ValueError:
            base = img_path.stem
    else:
        base = img_path.stem

    candidate = base
    idx = 2
    while candidate in used_stems:
        candidate = f"{base}_{idx}"
        idx += 1
    used_stems.add(candidate)
    return candidate


def build_comparison_strip(result: dict[str, Any]) -> np.ndarray:
    """Build a labeled 4-panel RGB comparison image: Original | Upper | Lower | Full."""
    structure = result["garment_structure"]
    panels = [
        result["processed_frame"],
        result["upper_agnostic_image"],
        result["lower_agnostic_image"],
        result["full_agnostic_image"],
    ]
    labels = [
        f"Original [{structure}]",
        "Upper Mask (1pc->Full)" if structure == "one_piece" else "Upper Mask Only",
        "Lower Mask (1pc->Full)" if structure == "one_piece" else "Lower Mask Only",
        "Full Mask (One-Piece)" if structure == "one_piece" else "Full Mask (OFF: 2-Piece)",
    ]

    strip = cv2.hconcat(panels)
    panel_h, panel_w = panels[0].shape[:2]
    header_h = 38
    header = np.full((header_h, strip.shape[1], 3), (30, 34, 42), dtype=np.uint8)

    for idx, title in enumerate(labels):
        x = idx * panel_w + 12
        cv2.putText(
            header,
            title,
            (x, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 247, 250),
            1,
            cv2.LINE_AA,
        )
        if idx > 0:
            cv2.line(header, (idx * panel_w, 4), (idx * panel_w, header_h - 4), (80, 88, 102), 1)
            cv2.line(strip, (idx * panel_w, 0), (idx * panel_w, panel_h - 1), (180, 185, 195), 1)

    return cv2.vconcat([header, strip])


def _save_overview_grid(strips_rgb: list[np.ndarray], output_path: Path, max_rows: int = 8) -> None:
    """Save a stacked overview grid for quick visual inspection across up to max_rows images."""
    if not strips_rgb:
        return
    selected = strips_rgb[:max_rows]
    grid = cv2.vconcat(selected) if len(selected) > 1 else selected[0]
    # scale down width slightly when stacking several rows to keep file size reasonable
    target_w = 1600
    if grid.shape[1] > target_w:
        scale = target_w / float(grid.shape[1])
        grid = cv2.resize(
            grid,
            (target_w, max(1, int(round(grid.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    write_png(output_path, grid, is_rgb=True)


def run_batch(
    input_path: Path,
    output_dir: Path,
    target_part: str = "auto",
    garment_mode: str = "auto",
    segmentation_method: str | None = None,
    save_masks: bool = False,
    recursive: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Run ImageProcessingPipeline over all images in input_path and export outputs + reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_files = collect_image_files(
        input_path,
        recursive=recursive,
        limit=limit,
        exclude_dir=output_dir,
    )
    if not image_files:
        return []

    pipeline = ImageProcessingPipeline(config=DEFAULT_CONFIG)
    records: list[dict[str, Any]] = []
    strips_rgb: list[np.ndarray] = []
    used_stems: set[str] = set()

    try:
        for img_path in image_files:
            rgb = read_image_rgb(img_path)
            if rgb is None:
                print(f"[SKIP] Unable to decode image: {img_path}")
                continue

            out = pipeline.process_frame(
                rgb,
                segmentation_method=segmentation_method,
                target_part=target_part,
                garment_mode=garment_mode,
            )

            stem = _unique_output_stem(img_path, input_path, used_stems)
            strip_rgb = build_comparison_strip(out)
            comparison_path = output_dir / f"{stem}_comparison.png"
            write_png(comparison_path, strip_rgb, is_rgb=True)
            strips_rgb.append(strip_rgb)

            if save_masks:
                for mask_key in (
                    "upper_clothing_mask",
                    "lower_clothing_mask",
                    "full_clothing_mask",
                    "preserve_mask",
                    "clothing_agnostic_image",
                ):
                    is_rgb = mask_key == "clothing_agnostic_image"
                    write_png(output_dir / f"{stem}_{mask_key}.png", out[mask_key], is_rgb=is_rgb)

            profile = out.get("body_profile", {})
            overlap_px = int(
                np.count_nonzero(
                    cv2.bitwise_and(out["upper_agnostic_mask"], out["lower_agnostic_mask"])
                )
            )
            record = {
                "filename": img_path.name,
                "source_path": str(img_path),
                "garment_structure": out["garment_structure"],
                "active_target": out["active_target"],
                "waist_split_y": out["waist_split_y"],
                "body_scale_category": profile.get("body_scale_category"),
                "body_scale_px": profile.get("body_scale_px"),
                "upper_mask_px": int(np.count_nonzero(out["upper_clothing_mask"])),
                "lower_mask_px": int(np.count_nonzero(out["lower_clothing_mask"])),
                "full_mask_px": int(np.count_nonzero(out["full_clothing_mask"])),
                "preserve_mask_px": int(np.count_nonzero(out["preserve_mask"])),
                "upper_lower_overlap_px": overlap_px,
                "latency_ms": out["latency_ms"],
                "comparison_file": comparison_path.name,
            }
            records.append(record)
            print(
                f"[OK] {img_path.name} -> structure={record['garment_structure']} | "
                f"target={record['active_target']} | "
                f"build={record['body_scale_category']} | "
                f"waist_y={record['waist_split_y']} | "
                f"overlap={overlap_px}px | "
                f"latency={record['latency_ms']} ms"
            )
    finally:
        pipeline.close()

    if not records:
        return []

    _save_overview_grid(strips_rgb, output_dir / "summary_grid.png")

    (output_dir / "results_summary.json").write_text(
        json.dumps({"processed_count": len(records), "results": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fieldnames = list(records[0].keys())
    with (output_dir / "results_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    return records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for batch custom-image testing."""
    parser = argparse.ArgumentParser(
        description="Run 02_Image_Processing multi-mask tests on a custom folder of saved images."
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "Dataset" / "Samples",
        help="Path to a folder of saved images or a single image file (default: Dataset/Samples).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=MODULE_DIR / "experiments" / "custom_results",
        help="Folder where comparison images and reports are written.",
    )
    parser.add_argument(
        "--target-part",
        choices=["auto", "upper", "lower", "full"],
        default="auto",
        help="Target part for active mask (full automatically falls back to default on 2-piece).",
    )
    parser.add_argument(
        "--garment-mode",
        choices=["auto", "one_piece", "two_piece"],
        default="auto",
        help="Override one-piece vs two-piece detection mode.",
    )
    parser.add_argument(
        "--method",
        choices=["mediapipe", "mediapipe_binary", "grabcut", "otsu"],
        default=None,
        help="Optional segmentation backend override.",
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        help="Also save individual binary masks and active agnostic image per input.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories inside --input-dir.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of images to process.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        print("--limit must be a positive integer.")
        return 1

    records = run_batch(
        input_path=args.input_dir,
        output_dir=args.output_dir,
        target_part=args.target_part,
        garment_mode=args.garment_mode,
        segmentation_method=args.method,
        save_masks=args.save_masks,
        recursive=args.recursive,
        limit=args.limit,
    )
    if not records:
        print(f"No readable images found at: {args.input_dir}")
        return 1

    print(f"\nDone! Processed {len(records)} image(s). Results saved to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
