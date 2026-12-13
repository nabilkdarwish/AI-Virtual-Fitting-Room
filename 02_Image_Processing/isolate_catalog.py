from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

MODEL_ID = "mattmdjaga/segformer_b2_clothes"
CLOTHING_CLASSES = {4, 5, 6, 7}
OTHER_CLOTHING_CLASSES: dict[str, set[int]] = {
    "Sarees": {4, 7},
    "Ties": {17},
    "Caps": {1},
    "Kurta Sets": {4, 5, 6, 7},
    "Scarves": {17},
    "Mufflers": {17},
    "Stoles": {17},
    "Jumpsuit": {4, 5, 6, 7},
    "Rompers": {4, 5, 6, 7},
    "Clothing Set": {4, 5, 6, 7},
    "Tracksuits": {4, 5, 6},
    "Salwar and Dupatta": {4, 5, 6, 7, 17},
    "Patiala": {4, 5, 6},
    "Salwar": {4, 5, 6},
    "Churidar": {4, 5, 6},
    "Lehenga Choli": {4, 5, 6, 7},
}
OUTERWEAR = {"Jackets", "Blazers", "Sweaters", "Sweatshirts", "Waistcoat", "Shrug", "Nehru Jackets"}


def is_garment(row: dict[str, str]) -> bool:
    return row["clothing_type"] in {"Tops", "Bottoms", "Dresses"} or row["articleType"] in OTHER_CLOTHING_CLASSES


def target_classes(row: dict[str, str]) -> set[int]:
    broad = row["clothing_type"]
    article = row["articleType"]
    if broad == "Tops":
        return {4, 7} if article in OUTERWEAR or article in {"Kurtas", "Kurtis", "Tunics", "Tshirts"} else {4}
    if broad == "Bottoms":
        return {5, 6}
    if broad == "Dresses":
        return {7}
    return OTHER_CLOTHING_CLASSES.get(article, CLOTHING_CLASSES)


def garment_cutout(rgb: np.ndarray, pred: np.ndarray, classes: set[int]) -> Image.Image | None:
    mask = np.isin(pred, sorted(classes)).astype(np.uint8) * 255
    h, w = mask.shape
    k = 3 if min(h, w) >= 30 else 1
    if k > 1:
        kernel = np.ones((k, k), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(areas.max())
        cleaned = np.zeros_like(mask)
        for label in range(1, n):
            area = stats[label, cv2.CC_STAT_AREA]
            if area >= max(2, largest * 0.035):
                cleaned[labels == label] = 255
        mask = cleaned
    area = int(np.count_nonzero(mask))
    if area < max(3, int(h * w * 0.003)) or area > h * w * 0.88:
        return None
    # Slight edge feathering preserves the garment while avoiding jagged transparent edges.
    alpha = cv2.GaussianBlur(mask, (3, 3), 0.45)
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return None
    pad_x, pad_y = max(1, w // 40), max(1, h // 40)
    x0, x1 = max(0, xs.min() - pad_x), min(w, xs.max() + pad_x + 1)
    y0, y1 = max(0, ys.min() - pad_y), min(h, ys.max() + pad_y + 1)
    rgba = np.dstack([rgb, alpha])[y0:y1, x0:x1]
    return Image.fromarray(rgba, mode="RGBA")


def white_background_cutout(image: Image.Image) -> Image.Image | None:
    """Recover a flat product shot when segmentation misses a small garment on white."""
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    background = np.median(border, axis=0)
    if float(background.mean()) < 235 or float(np.abs(border.astype(float) - background).max()) > 24:
        return None
    distance = np.linalg.norm(rgb.astype(np.float32) - background.astype(np.float32), axis=2)
    mask = (distance >= 18).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    largest_label = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    foreground = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    area = int(np.count_nonzero(foreground))
    if area < 8 or area > int(h * w * 0.45):
        return None
    ys, xs = np.where(foreground > 0)
    alpha = cv2.GaussianBlur(foreground, (3, 3), 0.45)
    rgba = np.dstack([rgb, alpha])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return Image.fromarray(rgba, mode="RGBA")


def isolate_image(image: Image.Image, pred: np.ndarray, row: dict[str, str]) -> tuple[Image.Image | None, str]:
    rgb = np.asarray(image.convert("RGB"))
    target = garment_cutout(rgb, pred, target_classes(row))
    if target is not None:
        return target, "target garment mask"
    # Fall back to all clothing classes when the classifier confuses a tunic, coat, or skirt label.
    target = garment_cutout(rgb, pred, {4, 5, 6, 7, 17})
    if target is not None:
        return target, "broad clothing mask"
    if row["articleType"] == "Ties":
        target = white_background_cutout(image)
        if target is not None:
            return target, "isolated tie recovered from white background"
    # Some source catalog entries are already isolated product shots on white; keep those intact.
    person_pixels = int(np.isin(pred, [2, 11, 12, 13, 14, 15]).sum())
    if person_pixels <= max(2, int(pred.size * 0.002)):
        return image.convert("RGBA"), "already isolated product"
    return None, "person detected without a reliable clothing mask"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path, help="Original Dataset/Catalog directory")
    ap.add_argument("--output", required=True, type=Path, help="New isolated Catalog directory")
    ap.add_argument("--limit", type=int, default=0, help="Process only the first N garments")
    args = ap.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    csv_path = source / "catalog_metadata.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8-sig", newline="")))
    image_by_id = {p.stem: p for p in source.rglob("*.jpg") if "HD_Studio" not in p.parts}
    candidates = [row for row in rows if is_garment(row) and row["product_id"] in image_by_id]
    if args.limit:
        candidates = candidates[: args.limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_ID).eval().to(device)
    output.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict[str, Any]] = []
    kept_csv: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []

    for index, row in enumerate(candidates, start=1):
        product_id = row["product_id"]
        src = image_by_id[product_id]
        try:
            image = Image.open(src).convert("RGB")
            rgb = np.asarray(image)
            inputs = processor(images=image, return_tensors="pt").to(device)
            with torch.inference_mode():
                logits = model(**inputs).logits
            logits = torch.nn.functional.interpolate(
                logits, size=(image.height, image.width), mode="bilinear", align_corners=False
            )
            pred = logits.argmax(dim=1)[0].byte().cpu().numpy()
            cutout, method = isolate_image(image, pred, row)
            if cutout is None:
                failures.append({"product_id": product_id, "articleType": row["articleType"], "source": str(src), "reason": method})
                continue
            rel_parent = src.parent.relative_to(source)
            rel_path = rel_parent / f"{product_id}.png"
            destination = output / rel_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            cutout.save(destination, optimize=True)
            metadata = {
                "product_id": product_id,
                "product_name": row["product_name"],
                "target_category": row["gender"],
                "clothing_type": row["clothing_type"],
                "sub_category": row["subCategory"],
                "article_type": row["articleType"],
                "color": row["color"],
                "image_path": (Path("Dataset") / "Catalog" / rel_path).as_posix(),
                "dataset_source": "ashraq/fashion-product-images-small",
            }
            output_rows.append(metadata)
            kept_csv.append(row)
        except Exception as exc:
            failures.append({"product_id": product_id, "articleType": row["articleType"], "source": f"{src}: {type(exc).__name__}: {exc}"})
        if index % 200 == 0:
            print(f"processed {index}/{len(candidates)}; isolated {len(output_rows)}; needs review {len(failures)}", flush=True)

    with (output / "catalog_metadata.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept_csv)
    (output / "catalog_metadata.json").write_text(json.dumps(output_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failures_path = output.parent / f"{output.name}_isolation_failures.csv"
    with failures_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["product_id", "articleType", "source", "reason"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(failures)

    hd_source = source / "HD_Studio"
    hd_metadata_path = hd_source / "hd_studio_catalog.json"
    hd_metadata = json.loads(hd_metadata_path.read_text(encoding="utf-8")) if hd_metadata_path.exists() else []
    hd_by_id = {str(item.get("product_id")): item for item in hd_metadata}
    hd_kept = []
    for old_path in sorted(hd_source.rglob("*.jpg")):
        product_id = old_path.stem
        relative = old_path.relative_to(source)
        out_path = output / relative.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.open(old_path).convert("RGBA").save(out_path, optimize=True)
        updated = dict(hd_by_id.get(product_id, {}))
        department = old_path.parent.name
        updated.setdefault("product_id", product_id)
        updated.setdefault("product_name", f"VITON-HD Studio Piece {product_id}")
        updated.setdefault("target_category", department)
        updated.setdefault("clothing_type", "Tops")
        updated.setdefault("sub_category", "Topwear")
        updated.setdefault("article_type", "Tops")
        updated.setdefault("color", "Studio")
        updated.setdefault("is_hd", True)
        updated.setdefault("dataset_source", "VITON-HD")
        updated["image_path"] = (Path("Dataset/Catalog") / relative.with_suffix(".png")).as_posix()
        hd_kept.append(updated)
    (output / "HD_Studio" / "hd_studio_catalog.json").write_text(
        json.dumps(hd_kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DONE: input_rows={len(rows)} candidates={len(candidates)} isolated={len(output_rows)} failures={len(failures)} hd_images={len(hd_kept)}", flush=True)


if __name__ == "__main__":
    main()
