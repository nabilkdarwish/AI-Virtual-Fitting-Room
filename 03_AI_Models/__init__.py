"""Public integration package for 03_AI_Models (Mohamed Alaa — AI / ML Engineer)."""

from __future__ import annotations

try:
    from .model_config import DEFAULT_MODEL_CONFIG, ModelConfig
    from .model_evaluation import benchmark_model_latency, evaluate_tryon_pair, run_full_evaluation
    from .model_inference import TryOnRefinerVTONModel, pack_refiner_tensors, run_vton_inference
    from .model_interface import BaseVTONModel, TryOnInferenceRequest, TryOnInferenceResult
    from .model_loader import LoadedModelHandle, ModelLoader, TryOnRefinerUNet, resolve_device
    from .model_manager import ModelManager, VRAMSnapshot, clear_gpu_cache, get_vram_snapshot
    from .model_research import (
        VTON_MODEL_CANDIDATES,
        VTONModelSpec,
        detect_local_hardware,
        evaluate_hardware_compatibility,
        export_research_report,
        generate_research_comparison_markdown,
        select_best_model_for_hardware,
    )
except ImportError:
    from model_config import DEFAULT_MODEL_CONFIG, ModelConfig
    from model_evaluation import benchmark_model_latency, evaluate_tryon_pair, run_full_evaluation
    from model_inference import TryOnRefinerVTONModel, pack_refiner_tensors, run_vton_inference
    from model_interface import BaseVTONModel, TryOnInferenceRequest, TryOnInferenceResult
    from model_loader import LoadedModelHandle, ModelLoader, TryOnRefinerUNet, resolve_device
    from model_manager import ModelManager, VRAMSnapshot, clear_gpu_cache, get_vram_snapshot
    from model_research import (
        VTON_MODEL_CANDIDATES,
        VTONModelSpec,
        detect_local_hardware,
        evaluate_hardware_compatibility,
        export_research_report,
        generate_research_comparison_markdown,
        select_best_model_for_hardware,
    )

__all__ = [
    # Config
    "ModelConfig",
    "DEFAULT_MODEL_CONFIG",
    # Research & Hardware Feasibility
    "VTONModelSpec",
    "VTON_MODEL_CANDIDATES",
    "detect_local_hardware",
    "evaluate_hardware_compatibility",
    "select_best_model_for_hardware",
    "generate_research_comparison_markdown",
    "export_research_report",
    # Unified Interface
    "BaseVTONModel",
    "TryOnInferenceRequest",
    "TryOnInferenceResult",
    # Loader & Architecture
    "TryOnRefinerUNet",
    "LoadedModelHandle",
    "ModelLoader",
    "resolve_device",
    # Manager & VRAM Telemetry
    "VRAMSnapshot",
    "ModelManager",
    "get_vram_snapshot",
    "clear_gpu_cache",
    # Inference
    "TryOnRefinerVTONModel",
    "pack_refiner_tensors",
    "run_vton_inference",
    # Evaluation
    "evaluate_tryon_pair",
    "benchmark_model_latency",
    "run_full_evaluation",
]
