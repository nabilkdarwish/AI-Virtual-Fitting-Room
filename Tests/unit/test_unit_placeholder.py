"""Repository-level unit smoke tests verifying cross-module configs, schemas, and imports."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_module(rel_path: str, mod_name: str):
    file_path = PROJECT_ROOT / rel_path
    assert file_path.is_file() and file_path.stat().st_size > 0, f"Missing or empty: {rel_path}"
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_all_four_core_module_configs_load_cleanly() -> None:
    cv_cfg = _load_module("01_Computer_Vision/vision_config.py", "_smoke_vision_config")
    ip_cfg = _load_module(
        "02_Image_Processing/image_processing_config.py", "_smoke_ip_config"
    )
    ai_cfg = _load_module("03_AI_Models/model_config.py", "_smoke_ai_config")
    vton_cfg = _load_module("04_Virtual_TryOn/tryon_config.py", "_smoke_tryon_config")

    assert cv_cfg.VisionConfig().frame_width > 0
    assert ip_cfg.ImageProcessingConfig().target_width == 512
    assert ai_cfg.DEFAULT_CONFIG.validate() is not None
    assert vton_cfg.DEFAULT_TRYON_CONFIG.validate().warping_method in ("tps", "perspective", "affine")


def test_catalog_metadata_json_schema_is_valid() -> None:
    meta_path = PROJECT_ROOT / "Dataset" / "Catalog" / "catalog_metadata.json"
    assert meta_path.is_file(), "Expected Dataset/Catalog/catalog_metadata.json to exist"
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert isinstance(data, list) and len(data) > 0
    required_fields = {"product_id", "product_name", "target_category", "clothing_type", "image_path"}
    sample = data[0]
    assert required_fields.issubset(sample.keys())
