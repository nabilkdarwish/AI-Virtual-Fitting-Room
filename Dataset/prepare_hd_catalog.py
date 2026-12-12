"""Build a high-resolution HD Studio catalog from the VITON-HD cloth subset."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = PROJECT_ROOT / "Dataset" / "Catalog"
HD_DIR = CATALOG_DIR / "HD_Studio"
OUTPUT_DIR = HD_DIR / "Women"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_hd_catalog(limit: int = 100) -> int:
    snapshot = snapshot_download(
        repo_id="TryOnVirtual/VITON-HD-TEST",
        repo_type="dataset",
        allow_patterns=["cloth/*.jpg"],
    )
    source_dir = Path(snapshot) / "cloth"
    files = sorted(source_dir.glob("*.jpg"))[:limit]
    items: list[dict[str, object]] = []

    for index, source in enumerate(files, start=1):
        product_id = f"HDW{index:03d}"
        output = OUTPUT_DIR / f"{product_id}.jpg"
        with Image.open(source) as image:
            rgb = image.convert("RGB")
            rgb.save(output, quality=95)

        items.append(
            {
                "product_id": product_id,
                "product_name": f"VITON-HD Studio Piece {index:03d}",
                "target_category": "Women",
                "clothing_type": "Tops",
                "sub_category": "Topwear",
                "article_type": "Tops",
                "color": "Studio",
                "is_hd": True,
                "image_path": str(output.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "dataset_source": "VITON-HD",
            }
        )

    catalog_file = HD_DIR / "hd_studio_catalog.json"
    catalog_file.write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"[HD Catalog] Exported {len(items)} high-resolution garments.")
    return len(items)


if __name__ == "__main__":
    prepare_hd_catalog()
