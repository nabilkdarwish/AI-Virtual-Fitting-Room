# 04_Virtual_TryOn

Core geometric alignment, articulated cloth warping, neural/geometric rendering orchestration, high-resolution compositing, and the unified `VirtualTryOnEngine`.

## Module Structure
1. `tryon_config.py`: Scaling factors, modesty filters, warping parameters, and engine configuration (`TryOnConfig`).
2. `garment_loader.py`: Catalog loading (`HD_Studio` + standard fashion metadata), GrabCut studio background isolation (`RGBA`), garment category normalization (`Tops`, `Bottoms`, `Dresses`, `Other`), articulated 3-part decomposition (`torso + 2 sleeves` or `pelvis + 2 legs`), and torso aspect measurement.
3. `garment_alignment.py`: Pose-adaptive body geometry estimation (`GarmentAligner`) supporting full-body and close-up webcam framing, cropped/regular/longline/galabeya hem scaling, articulated arm/leg tracking, and deadband + adaptive EMA temporal smoothing.
4. `garment_warping.py`: ROI-bounded Thin-Plate Spline (`tps`), `perspective`, and `affine` garment warpers (`GarmentWarper`).
5. `ai_handoff.py`: Standardized bundle builder packaging outputs from `01_Computer_Vision`, `02_Image_Processing`, and `04_Virtual_TryOn` into `AIModelInputBundle` for `03_AI_Models`.
6. `rendering.py`: Neural output refinement (`refine_ai_output`), CPU geometric fallback (`render_geometric_fallback`), CIE LAB lighting adaptation, and two-piece outfit layering (`combine_outfit_layers`).
7. `compositor.py`: Reverse letterbox un-padding back to native camera resolution without black bars, supporting `mirror`, `split`, and `side_by_side` views.
8. `tryon_engine.py`: Thread-safe `VirtualTryOnEngine` coordinating synchronous/asynchronous IP segmentation, pose tracking, garment warping, AI inference, and compositing.
9. `run_tryon_demo.py`: Standalone live webcam / studio photo preview runner.

## Garment Classification & Sizing Rules
- Specific `article_type` and robe/one-piece keywords (`Dresses`, `Galabeya`, `Thobe`, `Abaya`, `Kaftan`, `Gown`, `Jumpsuit`) take precedence over generic catalog tags so full-length outfits route through the `Dresses` (`full_agnostic_mask`) pipeline and clear the `Bottoms` slot cleanly.
- Longline tops (`Kurtas`, `Kurtis`, `Tunics`) and cropped silhouettes (`cropped` profile or aspect-derived offsets) follow true garment cut proportions (`body_length_profile` / `hem_extension_ratio`) rather than stretching short tops over baggy underlying clothing.
- Items categorized as `Other` (multi-piece sets or accessories) remain visible in the catalog for review and raise a clear validation error if selected as a single wearable garment.
- When calling `load_from_path`, `load_from_array`, or `process_frame` on uncataloged images, explicitly pass `clothing_type` (`"Tops"`, `"Bottoms"`, or `"Dresses"`).

## Integration Example

```python
import importlib

tryon = importlib.import_module("04_Virtual_TryOn")

with tryon.VirtualTryOnEngine(device="auto") as engine:
    out = engine.process_frame(
        frame_bgr,
        top_id="HDM_W01",
        bottom_id="HDM_B01",
        live_mode=True,
        use_ai=True,
        view_mode="mirror",
    )
    final_frame_bgr = out.output_bgr
```

## Tests & Standalone Demo
```bash
pytest 04_Virtual_TryOn/tests -v
python 04_Virtual_TryOn/run_tryon_demo.py
```
