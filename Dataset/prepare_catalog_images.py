"""Export catalog images from the downloaded HuggingFace parquet shards."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "Dataset"
CATALOG_DIR = DATASET_DIR / "Catalog"
METADATA_FILE = CATALOG_DIR / "catalog_metadata.json"

SHARDS = (
    "data/train-00000-of-00002-6cff4c59f91661c3.parquet",
    "data/train-00001-of-00002-bb459e5ac5f01e71.parquet",
)


def _decode_image(image_value: object) -> Image.Image | None:
    if not isinstance(image_value, dict):
        return None
    raw = image_value.get("bytes")
    if not isinstance(raw, (bytes, bytearray)):
        return None
    try:
        with Image.open(io.BytesIO(bytes(raw))) as image:
            return image.convert("RGB")
    except Exception:
        return None


def prepare_catalog() -> tuple[int, int]:
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    targets = {
        str(item["product_id"]): item
        for item in metadata
        if item.get("product_id") and item.get("image_path")
    }
    exported: set[str] = set()

    for shard_name in SHARDS:
        shard = hf_hub_download(
            repo_id="ashraq/fashion-product-images-small",
            filename=shard_name,
            repo_type="dataset",
        )
        parquet_file = pq.ParquetFile(shard)
        for batch in parquet_file.iter_batches(
            batch_size=256,
            columns=["id", "image"],
        ):
            rows = batch.to_pydict()
            for product_id, image_value in zip(rows["id"], rows["image"]):
                product_id_text = str(product_id)
                item = targets.get(product_id_text)
                if item is None or product_id_text in exported:
                    continue
                image = _decode_image(image_value)
                if image is None:
                    continue
                output = (PROJECT_ROOT / str(item["image_path"])).resolve()
                output.parent.mkdir(parents=True, exist_ok=True)
                image.save(output, format="JPEG", quality=92)
                exported.add(product_id_text)

    missing = sorted(set(targets) - exported)
    print(f"[Catalog] Exported {len(exported)} of {len(targets)} catalog images.")
    if missing:
        print(f"[Catalog] Missing IDs: {', '.join(missing)}")
    return len(exported), len(missing)


if __name__ == "__main__":
    prepare_catalog()
