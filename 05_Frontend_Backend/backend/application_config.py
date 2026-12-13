"""Central configuration for 05_Frontend_Backend FastAPI server and Virtual Mirror."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
MODULE_DIR = BACKEND_DIR.parent
PROJECT_ROOT = MODULE_DIR.parent
FRONTEND_DIR = MODULE_DIR / "frontend"
SNAPSHOTS_DIR = MODULE_DIR / "snapshots"
CUSTOM_GARMENTS_DIR = MODULE_DIR / "custom_garments"


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings for the Virtual Fitting Room web backend."""

    app_title: str = "AI Virtual Fitting Room"
    app_version: str = "1.1.0"
    host: str = os.environ.get("VFR_HOST", "127.0.0.1")
    port: int = int(os.environ.get("VFR_PORT", "8000"))

    # Laptop webcam capture settings (gentle on CPU/GPU)
    camera_index: int = int(os.environ.get("VFR_CAMERA_INDEX", "0"))
    camera_width: int = 640
    camera_height: int = 480
    target_stream_fps: float = 20.0
    jpeg_quality: int = 86
    max_upload_mb: int = 15

    # Default selections
    default_top_id: str = "HDM_W01"
    default_device: str = os.environ.get("VFR_DEVICE", "auto")
    tps_grid_stride: int = 8

    # Paths
    project_root: Path = PROJECT_ROOT
    frontend_dir: Path = FRONTEND_DIR
    snapshots_dir: Path = SNAPSHOTS_DIR
    custom_garments_dir: Path = CUSTOM_GARMENTS_DIR
    kids_sample_path: Path = PROJECT_ROOT / "Dataset" / "Samples" / "sample_boy_fullbody.jpg"


DEFAULT_APP_CONFIG = AppConfig()
