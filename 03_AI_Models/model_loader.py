"""
model_loader.py - loads pretrained weights (Hugging Face / local path) and moves them to the device.

Automatically downloads the CatVTON Space code (`zhengchong/CatVTON`) and model weights
(`zhengchong/CatVTON` + `booksforcharlie/stable-diffusion-inpainting`) when `cfg.auto_download=True`.
The CatVTON repo has its own `model/` package and `utils.py`; this project never defines modules with those names.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import threading
import time

from model_config import DEFAULT_CONFIG, ModelConfig


class ModelLoadError(RuntimeError):
    """Raised when CatVTON code, PyTorch/CUDA, or model weights cannot be loaded."""


def ensure_catvton_code(catvton_dir: str, *, auto_download: bool = True) -> str:
    """
    Ensure CatVTON's `model/pipeline.py` exists at `catvton_dir`.

    If missing and `auto_download=True`, downloads the Hugging Face Space
    `zhengchong/CatVTON` via `huggingface_hub.snapshot_download` (with `git clone` fallback).
    """
    pipeline_py = os.path.join(catvton_dir, "model", "pipeline.py")
    if os.path.isfile(pipeline_py):
        return catvton_dir

    if not auto_download:
        raise ModelLoadError(
            f"CatVTON code not found at {catvton_dir}. "
            "Run `python download_models.py` or set CATVTON_DIR."
        )

    os.makedirs(catvton_dir, exist_ok=True)
    hf_err: Exception | None = None
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="zhengchong/CatVTON",
            repo_type="space",
            local_dir=catvton_dir,
        )
        if os.path.isfile(pipeline_py):
            return catvton_dir
    except Exception as exc:  # noqa: BLE001
        hf_err = exc

    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://huggingface.co/spaces/zhengchong/CatVTON",
                catvton_dir,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception as git_exc:
        raise ModelLoadError(
            f"Failed to download CatVTON code into {catvton_dir}. "
            f"HF error: {hf_err}; git error: {git_exc}"
        ) from git_exc

    if not os.path.isfile(pipeline_py):
        raise ModelLoadError(
            f"CatVTON code downloaded to {catvton_dir}, but model/pipeline.py is missing."
        )
    return catvton_dir


class CatVTONLoader:
    """Loads the CatVTON pipeline ONCE and keeps it in memory."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.pipeline = None
        self.load_seconds: float | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.pipeline is not None

    def _prepare_imports(self) -> None:
        d = ensure_catvton_code(
            self.cfg.catvton_dir, auto_download=self.cfg.auto_download
        )
        while d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)  # the repo must come first (its `model/` and `utils.py`)
        sys.path_importer_cache.pop(d, None)
        importlib.invalidate_caches()
        m = sys.modules.get("model")
        if m is not None and d not in str(
            getattr(m, "__file__", None) or list(getattr(m, "__path__", []))
        ):
            sys.modules.pop("model", None)

    def load(self):
        with self._lock:
            if self.pipeline is not None:
                return self.pipeline
            try:
                import torch
            except ImportError as e:
                raise ModelLoadError("PyTorch is not installed.") from e

            device = self.cfg.resolved_device()
            if device != "cuda":
                raise ModelLoadError(
                    "CatVTON needs a CUDA GPU (CPU inference is impractically slow). "
                    "Use backend='baseline' or enable a GPU."
                )
            if not torch.cuda.is_available():
                raise ModelLoadError("CUDA requested but no GPU is available.")

            self._prepare_imports()
            try:
                from model.pipeline import CatVTONPipeline  # official CatVTON code
            except ImportError as e:
                raise ModelLoadError(
                    f"Failed to import CatVTONPipeline from {self.cfg.catvton_dir}: {e}. "
                    "Run `python download_models.py` to install missing dependencies."
                ) from e

            dtype = self.cfg.dtype
            if dtype == "bf16" and not torch.cuda.is_bf16_supported():
                dtype = "fp16"
            tdt = {
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
                "fp32": torch.float32,
            }[dtype]

            t0 = time.perf_counter()
            if os.path.isdir(self.cfg.attn_repo):
                repo_path = self.cfg.attn_repo
            else:
                try:
                    from huggingface_hub import snapshot_download
                except ImportError as e:
                    raise ModelLoadError(
                        "huggingface_hub is required to download weights."
                    ) from e
                repo_path = snapshot_download(repo_id=self.cfg.attn_repo)

            self.pipeline = CatVTONPipeline(
                base_ckpt=self.cfg.base_ckpt,
                attn_ckpt=repo_path,
                attn_ckpt_version=self.cfg.attn_version,
                weight_dtype=tdt,
                device=device,
                skip_safety_check=True,
            )
            self.load_seconds = time.perf_counter() - t0
            return self.pipeline

    def unload(self) -> None:
        with self._lock:
            self.pipeline = None
            try:
                import gc

                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


def load_model(cfg: ModelConfig | None = None) -> CatVTONLoader:
    """Create and load a `CatVTONLoader` for the given configuration."""
    loader = CatVTONLoader(cfg or DEFAULT_CONFIG)
    loader.load()
    return loader
