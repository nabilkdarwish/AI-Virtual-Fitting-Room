"""Central application configuration for the FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parents[1]

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class ApplicationConfig:
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    streamlit_port: int = 8501
    debug_mode: bool = True
    log_level: str = "INFO"
    camera_index: int = 0
    camera_frame_width: int = 1280
    camera_frame_height: int = 720
    camera_target_fps: int = 30
    camera_mirror_mode: bool = True
    laptop_fullscreen: bool = False
    device: str = "cuda"
    model_precision: str = "fp16"
    inference_batch_size: int = 1
    max_inference_timeout_sec: float = 5.0
    models_dir: Path = PROJECT_ROOT / "Models"
    dataset_dir: Path = PROJECT_ROOT / "Dataset"
    catalog_dir: Path = PROJECT_ROOT / "Dataset" / "Catalog"
    enable_voice_control: bool = True
    voice_language: str = "en-US"
    voice_energy_threshold: int = 300

    @classmethod
    def from_env(cls) -> "ApplicationConfig":
        models_dir = Path(os.getenv("MODELS_DIR", str(cls.models_dir))).resolve()
        dataset_dir = Path(os.getenv("DATASET_DIR", str(cls.dataset_dir))).resolve()
        catalog_dir = Path(os.getenv("CATALOG_DIR", str(cls.catalog_dir))).resolve()
        return cls(
            backend_host=os.getenv("BACKEND_HOST", "127.0.0.1"),
            backend_port=_env_int("BACKEND_PORT", 8000),
            streamlit_port=_env_int("STREAMLIT_PORT", 8501),
            debug_mode=_env_bool("DEBUG_MODE", True),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            camera_index=_env_int("CAMERA_INDEX", 0),
            camera_frame_width=_env_int("CAMERA_FRAME_WIDTH", 1280),
            camera_frame_height=_env_int("CAMERA_FRAME_HEIGHT", 720),
            camera_target_fps=_env_int("CAMERA_TARGET_FPS", 30),
            camera_mirror_mode=_env_bool("CAMERA_MIRROR_MODE", True),
            laptop_fullscreen=_env_bool("LAPTOP_FULLSCREEN", False),
            device=os.getenv("DEVICE", "cuda"),
            model_precision=os.getenv("MODEL_PRECISION", "fp16"),
            inference_batch_size=_env_int("INFERENCE_BATCH_SIZE", 1),
            max_inference_timeout_sec=_env_float("MAX_INFERENCE_TIMEOUT_SEC", 5.0),
            models_dir=models_dir,
            dataset_dir=dataset_dir,
            catalog_dir=catalog_dir,
            enable_voice_control=_env_bool("ENABLE_VOICE_CONTROL", True),
            voice_language=os.getenv("VOICE_LANGUAGE", "en-US"),
            voice_energy_threshold=_env_int("VOICE_ENERGY_THRESHOLD", 300),
        )


settings = ApplicationConfig.from_env()