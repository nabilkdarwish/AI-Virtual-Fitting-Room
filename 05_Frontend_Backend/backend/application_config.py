"""Central configuration for 05_Frontend_Backend FastAPI server and Virtual Mirror."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
MODULE_DIR = BACKEND_DIR.parent
PROJECT_ROOT = MODULE_DIR.parent
FRONTEND_DIR = MODULE_DIR / "frontend"
SNAPSHOTS_DIR = MODULE_DIR / "snapshots"


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    """Read an integer environment variable safely (bad values fall back to `default`)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError:
        return default
    return val if lo <= val <= hi else default


def _default_cors_origins() -> tuple[str, ...]:
    port = _env_int("VFR_PORT", 8000, 1, 65535)
    return (
        f"http://127.0.0.1:{port}",
        f"http://localhost:{port}",
        "http://127.0.0.1:5173",  # optional Vite dev server
        "http://localhost:5173",
    )


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings for the Virtual Fitting Room web backend."""

    app_title: str = "AI Virtual Fitting Room"
    app_version: str = "1.1.0"
    host: str = os.environ.get("VFR_HOST", "127.0.0.1")
    port: int = _env_int("VFR_PORT", 8000, 1, 65535)

    # only these browser origins may call the API (the UI itself is served same-origin).
    cors_origins: tuple[str, ...] = field(default_factory=_default_cors_origins)

    # laptop webcam capture settings (gentle on CPU/GPU)
    camera_index: int = _env_int("VFR_CAMERA_INDEX", 0, 0, 9)
    camera_fallback_indices: tuple[int, ...] = (0, 1, 2)
    camera_width: int = 640
    camera_height: int = 480
    camera_max_read_failures: int = 30  # ~1 s of failed reads -> reopen / fall back
    target_stream_fps: float = 20.0
    jpeg_quality: int = 86

    # upload limits
    max_upload_bytes: int = 15 * 1024 * 1024
    max_upload_side_px: int = 960

    # default selections
    default_top_id: str = "HDM_W01"
    default_device: str = os.environ.get("VFR_DEVICE", "auto")
    tps_grid_stride: int = 8

    # paths
    project_root: Path = PROJECT_ROOT
    frontend_dir: Path = FRONTEND_DIR
    snapshots_dir: Path = SNAPSHOTS_DIR
    kids_sample_path: Path = PROJECT_ROOT / "Dataset" / "Samples" / "sample_boy_fullbody.jpg"


DEFAULT_APP_CONFIG = AppConfig()
