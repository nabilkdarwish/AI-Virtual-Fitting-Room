"""
model_manager.py - owns the loaded model, watches GPU memory, and degrades gracefully.

Order on a request (backend="catvton"):
  1. run with the requested settings
  2. if CUDA out-of-memory: free cache and retry at the "fast" preset (smaller resolution, fewer steps)
  3. if still failing (or no GPU / model missing) and cfg.allow_fallback: use the classical baseline on CPU
     and SAY SO in the returned info (backend_used="baseline", fallback_reason=...).
     CatVTON itself is NOT run on CPU (impractically slow).
If cfg.allow_fallback is False (use this for experiments!) errors are raised instead of silently
producing baseline images that could be mistaken for model results.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import replace

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from model_config import PRESETS, ModelConfig
from model_inference import baseline_tryon, catvton_infer, timed
from model_loader import CatVTONLoader
from model_preprocessing import prepare_inputs_with_meta, restore_to_orig_size


# ---------------------------------------------------------------- backends (swap models here)
class BaselineBackend:
    name = "baseline"

    def load(self, cfg: ModelConfig):
        return None

    def unload(self) -> None:
        pass

    def infer(self, person, garment, mask, cfg: ModelConfig):
        return baseline_tryon(person, garment, mask)


class CatVTONBackend:
    name = "catvton"

    def __init__(self) -> None:
        self._loader: CatVTONLoader | None = None

    @staticmethod
    def _weight_key(cfg: ModelConfig) -> tuple[str, str, str, str, str, str]:
        return (
            cfg.catvton_dir,
            cfg.base_ckpt,
            cfg.attn_repo,
            cfg.attn_version,
            cfg.dtype,
            cfg.resolved_device(),
        )

    def load(self, cfg: ModelConfig):
        if self._loader is None or self._loader.cfg != cfg:
            if (
                self._loader is not None
                and self._loader.loaded
                and self._weight_key(self._loader.cfg) == self._weight_key(cfg)
            ):
                self._loader.cfg = (
                    cfg  # same weights, only steps/resolution/seed changed
                )
            else:
                if self._loader is not None:
                    self._loader.unload()
                self._loader = CatVTONLoader(cfg)
        return self._loader.load()

    def unload(self) -> None:
        if self._loader is not None:
            self._loader.unload()
            self._loader = None

    def infer(self, person, garment, mask, cfg: ModelConfig):
        pipe = self.load(cfg)
        return catvton_infer(pipe, person, garment, mask, cfg)


# To add another model (e.g. IDM-VTON): write a class with name/load/unload/infer(person, garment, mask, cfg)
# and call register_backend("idm_vton", IDMVTONBackend). Nothing else in the project changes.
_REGISTRY = {"baseline": BaselineBackend, "catvton": CatVTONBackend}


def register_backend(name: str, cls) -> None:
    _REGISTRY[name] = cls


def gpu_info():
    """Real-time GPU numbers (MB) or None when there is no CUDA GPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        return dict(
            name=torch.cuda.get_device_name(0),
            total_mb=total / 1e6,
            free_mb=free / 1e6,
            allocated_mb=torch.cuda.memory_allocated() / 1e6,
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
        )
    except ImportError:
        return None


def _is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


class ModelManager:
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        self.cfg = cfg or ModelConfig()
        self._backends: dict[str, object] = {}
        self._lock = threading.RLock()

    def _backend(self, name: str):
        if name not in _REGISTRY:
            raise ValueError(f"unknown backend '{name}'. Registered: {list(_REGISTRY)}")
        if name not in self._backends:
            self._backends[name] = _REGISTRY[name]()
        return self._backends[name]

    def _run_once(
        self,
        backend_name: str,
        person_in,
        garment_in,
        mask_in,
        cfg: ModelConfig,
        *,
        restore_orig_size: bool = False,
    ):
        person, garment, mask, meta = prepare_inputs_with_meta(
            person_in,
            garment_in,
            mask_in,
            size=cfg.resolution,
            dilate_px=cfg.mask_dilate_px,
        )
        b = self._backend(backend_name)
        b.load(cfg)
        img, dt, mem = timed(b.infer, person, garment, mask, cfg)
        if restore_orig_size:
            img = restore_to_orig_size(img, meta["orig_size"], meta["content_box"])
        return img, dt, mem

    def run(
        self,
        person_in,
        garment_in,
        mask_in,
        cfg: ModelConfig | None = None,
        *,
        restore_orig_size: bool = False,
    ):
        """Returns `(PIL.Image.Image, info_dict)`."""
        with self._lock:
            cfg = cfg or self.cfg
            requested_backend = cfg.backend
            effective_backend = requested_backend
            if effective_backend == "auto":
                effective_backend = (
                    "catvton" if cfg.resolved_device() == "cuda" else "baseline"
                )

            info = dict(
                backend_requested=requested_backend,
                backend_used=effective_backend,
                resolution=cfg.resolution,
                steps=cfg.steps,
                fallback_reason=None,
                retries=0,
            )
            if effective_backend == "baseline":
                img, dt, _ = self._run_once(
                    "baseline",
                    person_in,
                    garment_in,
                    mask_in,
                    cfg,
                    restore_orig_size=restore_orig_size,
                )
                return img, {**info, "seconds": dt, "peak_gpu_MB": None}

            attempts = [cfg]
            fast = replace(cfg, **PRESETS["fast"])
            if (fast.resolution, fast.steps) != (cfg.resolution, cfg.steps):
                attempts.append(fast)

            last_err: BaseException | None = None
            for i, c in enumerate(attempts):
                try:
                    img, dt, mem = self._run_once(
                        effective_backend,
                        person_in,
                        garment_in,
                        mask_in,
                        c,
                        restore_orig_size=restore_orig_size,
                    )
                    return img, {
                        **info,
                        "resolution": c.resolution,
                        "steps": c.steps,
                        "retries": i,
                        "seconds": dt,
                        "peak_gpu_MB": mem,
                    }
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    if _is_oom(e):
                        self._backend(
                            effective_backend
                        )  # keep weights, free activations
                        try:
                            import gc

                            import torch

                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except ImportError:
                            pass
                        continue  # try the smaller preset
                    break  # non-memory error: no point retrying

            assert last_err is not None
            reason = f"{type(last_err).__name__}: {last_err}"
            if not cfg.allow_fallback:
                raise last_err
            img, dt, _ = self._run_once(
                "baseline",
                person_in,
                garment_in,
                mask_in,
                cfg,
                restore_orig_size=restore_orig_size,
            )
            return img, {
                **info,
                "backend_used": "baseline",
                "fallback_reason": reason,
                "seconds": dt,
                "peak_gpu_MB": None,
            }

    def stats(self):
        return gpu_info()

    def shutdown(self) -> None:
        with self._lock:
            for b in self._backends.values():
                b.unload()
            self._backends.clear()
