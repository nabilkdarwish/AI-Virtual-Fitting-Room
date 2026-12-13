"""GPU VRAM monitor, model lifecycle cache, and automatic CUDA OOM -> CPU fallback (`model_manager.py`)."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import torch

try:
    from .model_config import DEFAULT_MODEL_CONFIG, ModelConfig
    from .model_loader import LoadedModelHandle, ModelLoader
except ImportError:
    from model_config import DEFAULT_MODEL_CONFIG, ModelConfig
    from model_loader import LoadedModelHandle, ModelLoader


@dataclass(frozen=True)
class VRAMSnapshot:
    """Real-time GPU memory telemetry snapshot (in megabytes)."""

    cuda_available: bool
    gpu_name: str
    total_mb: float
    allocated_mb: float
    reserved_mb: float
    free_mb: float
    peak_allocated_mb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "total_mb": self.total_mb,
            "allocated_mb": self.allocated_mb,
            "reserved_mb": self.reserved_mb,
            "free_mb": self.free_mb,
            "peak_allocated_mb": self.peak_allocated_mb,
        }


def get_vram_snapshot() -> VRAMSnapshot:
    """Query actual PyTorch CUDA memory usage safely (returns zeros on CPU-only machines)."""
    if not torch.cuda.is_available():
        return VRAMSnapshot(
            cuda_available=False,
            gpu_name="CPU",
            total_mb=0.0,
            allocated_mb=0.0,
            reserved_mb=0.0,
            free_mb=0.0,
            peak_allocated_mb=0.0,
        )

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
    mb = 1024.0 * 1024.0
    return VRAMSnapshot(
        cuda_available=True,
        gpu_name=str(props.name),
        total_mb=round(total_bytes / mb, 2),
        allocated_mb=round(torch.cuda.memory_allocated(idx) / mb, 2),
        reserved_mb=round(torch.cuda.memory_reserved(idx) / mb, 2),
        free_mb=round(free_bytes / mb, 2),
        peak_allocated_mb=round(torch.cuda.max_memory_allocated(idx) / mb, 2),
    )


def clear_gpu_cache() -> None:
    """Release unused cached CUDA memory blocks safely."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ModelManager:
    """Manages VTON model loading, VRAM safety checks, and graceful GPU -> CPU fallback."""

    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG) -> None:
        self.config = config
        self.loader = ModelLoader(config=config)
        self._handles: dict[str, LoadedModelHandle] = {}
        self.last_fallback_reason: str | None = None

    def get_vram_status(self) -> VRAMSnapshot:
        """Return live GPU memory snapshot."""
        return get_vram_snapshot()

    def _choose_safe_device(self, requested_device: str | None = None) -> str:
        req = (requested_device or self.config.device).strip().lower()
        if req == "cpu" or not torch.cuda.is_available():
            return "cpu"

        snap = get_vram_snapshot()
        if snap.free_mb < self.config.min_free_vram_mb:
            if self.config.enable_cpu_fallback:
                self.last_fallback_reason = (
                    f"Free VRAM ({snap.free_mb:.1f} MB) below safety threshold "
                    f"({self.config.min_free_vram_mb:.1f} MB); falling back to CPU."
                )
                return "cpu"
        return "cuda"

    def get_model(
        self,
        model_id: str | None = None,
        device: str | None = None,
        force_reload: bool = False,
    ) -> LoadedModelHandle:
        """Load or retrieve a cached VTON model handle with VRAM safety checks."""
        active_id = (model_id or self.config.active_backend).strip().lower()
        safe_device = self._choose_safe_device(device)
        cache_key = f"{active_id}::{safe_device}"

        if not force_reload and cache_key in self._handles:
            return self._handles[cache_key]

        if active_id == "tryon_refiner":
            try:
                handle = self.loader.load_tryon_refiner(device=safe_device)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if safe_device == "cuda" and self.config.enable_cpu_fallback:
                    clear_gpu_cache()
                    self.last_fallback_reason = f"CUDA load failed ({exc}); fell back to CPU."
                    handle = self.loader.load_tryon_refiner(device="cpu")
                    cache_key = f"{active_id}::cpu"
                else:
                    raise
            self._handles[cache_key] = handle
            return handle

        raise ValueError(
            f"Unsupported model backend: {active_id!r}. Supported local backend: 'tryon_refiner'."
        )

    def fallback_to_cpu(self, handle: LoadedModelHandle, reason: str = "CUDA OOM") -> LoadedModelHandle:
        """Move an active CUDA model handle cleanly onto CPU after an OOM or runtime failure."""
        self.last_fallback_reason = reason
        handle.model.to("cpu")
        handle.model.eval()
        handle.device = "cpu"
        handle.use_fp16 = False
        clear_gpu_cache()
        self._handles[f"{handle.model_id}::cpu"] = handle
        return handle

    def unload_all(self) -> None:
        """Unload all cached models and reclaim GPU VRAM."""
        self._handles.clear()
        clear_gpu_cache()
