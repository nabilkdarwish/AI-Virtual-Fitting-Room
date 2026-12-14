# 03_AI_Models

Neural refinement architecture (`TryOnRefinerUNet`), model comparative benchmarking, CUDA FP16 inference with automatic CPU fallback, and CIE LAB color/shading fusion for real-time virtual try-on.

## Module Structure
1. `model_config.py`: Device configuration (`auto` / `cuda` / `cpu`), FP16 precision flags, VRAM guard thresholds, and checkpoint path (`Models/checkpoints/tryon_refiner_best.pt`).
2. `model_research.py`: Comparative architectural benchmark covering `IDM-VTON`, `CatVTON`, `VITON-HD`, `SD-1.5 Inpainting`, and `TryOnRefinerUNet` under local GPU constraints.
3. `model_interface.py`: Unified interface (`BaseVTONModel`, `TryOnInferenceRequest`, `TryOnInferenceResult`) decoupling model implementation from `04_Virtual_TryOn`.
4. `model_loader.py`: `TryOnRefinerUNet` definition (Residual GroupNorm + Squeeze-and-Excitation composition U-Net, 1.69M parameters) and checkpoint weight loading.
5. `model_manager.py`: Real-time GPU VRAM telemetry (`get_vram_snapshot`) and safe `fallback_to_cpu` recovery on out-of-memory errors.
6. `model_inference.py`: `TryOnRefinerVTONModel` & `run_vton_inference` executing FP16 forward pass, room lighting adaptation in CIE LAB space, fold shading transfer, scoped preservation masking, leftover old-garment cleanup, and collar/hem shadow compositing.
7. `model_evaluation.py`: Evaluation harness measuring latency, VRAM, `PSNR`, `SSIM`, and preservation-zone fidelity, exporting charts inside `experiments/`.

## Integration Interface

```python
import importlib

tryon = importlib.import_module("04_Virtual_TryOn")
ai_models = importlib.import_module("03_AI_Models")

ai_inputs = tryon.prepare_inputs_for_ai_models(
    garment="HDM001",
    frame_or_cv_result=cv_result,
    warp_mode="tps",
)

ai_result = ai_models.run_vton_inference(ai_inputs)
# Outputs:
# - ai_result.tryon_image (512, 512, 3) uint8 RGB
# - ai_result.rendered_layer_rgb, ai_result.composition_mask, ai_result.effective_alpha
# - ai_result.device_used, ai_result.precision_used, ai_result.latency_ms, ai_result.peak_vram_mb
```

## Tests & Evaluation
```bash
pytest 03_AI_Models/tests -v
python 03_AI_Models/model_evaluation.py
```

Note: `PSNR` and `SSIM` computed against the unmodified input image measure preservation fidelity rather than standalone garment realism; qualitative visual inspection alongside preservation-zone PSNR provides the primary verification signal.
