# 02_Image_Processing

Frame preprocessing, multiclass body/clothing parsing, skin/head preservation masking, and clothing-agnostic image synthesis for virtual try-on.

## Setup Prerequisites
- **Python:** 3.10 - 3.12 (`mediapipe>=0.10.0`, `numpy>=1.24.0`, `opencv-python`).
- **Pretrained Models:** Run once after cloning to fetch `.tflite` assets into `Models/pretrained/`:
  ```bash
  python 02_Image_Processing/download_models.py
  ```

## Module Structure
1. `image_processing_config.py`: Target dimensions (`512x512`), filter kernel sizes, segmentation thresholds, and model paths.
2. `preprocessing.py`: Aspect-preserving resize (`resize_with_padding`), bilateral/Gaussian denoising, CIE LAB CLAHE illumination normalization, and landmark keypoint rescaling.
3. `human_segmentation.py`: Person segmentation via MediaPipe `ImageSegmenter` (`selfie_multiclass_256x256.tflite` and `selfie_segmenter.tflite`) plus classical baselines (`GrabCut`, `Otsu`).
4. `body_parsing.py`: Separation of head/hair/face, neck, arms, hands, torso, and footwear for protection (`preserve_mask`).
5. `clothing_segmentation.py`: Upper/lower/full garment region isolation subtracting skin and protected regions, with automatic one-piece vs. two-piece structure detection.
6. `image_enhancement.py`: Morphological refinement (`Opening`, `Closing`, `Dilation`, `Erosion`) and edge feathering (`feather_mask_edges`).
7. `mask_generation.py`: Generation of `clothing_agnostic_image` (`upper_agnostic_image`, `lower_agnostic_image`, `full_agnostic_image`) and `ImageProcessingPipeline`.
8. `download_models.py`: Automated downloader for `.tflite` MediaPipe models.
9. `evaluate_experiments.py` & `run_custom_images.py`: Experimental benchmark and sample visual exporter under `experiments/`.

> **Reproducibility Note:** `experiments/metrics_summary.json` records historical metrics computed on an 8-sample benchmark set whose full ground-truth masks are not distributed inside `Dataset/Samples`. Treat those JSON figures as historical reference values until full paired ground-truth masks are provided.

## Standardized Pipeline API

```python
import importlib

ip = importlib.import_module("02_Image_Processing")
cv_mod = importlib.import_module("01_Computer_Vision")

# Accepts outputs directly from 01_Computer_Vision
out = ip.process_cv_result(cv_res, catalog_clothing_type="Tops")

# Or call stage-by-stage functions explicitly:
enhanced, kp, info = ip.enhance_camera_frame(frame_rgb, keypoints_dict)
seg = ip.isolate_person_from_background(enhanced)
agnostic = ip.generate_clothing_agnostic_mask(frame_rgb, keypoints_dict)
refined_mask, alpha = ip.refine_and_feather_mask(agnostic["clothing_mask"])

ai_payload = ip.deliver_to_ai_models(frame_rgb, keypoints_dict, catalog_clothing_type="Tops")
tryon_payload = ip.deliver_to_virtual_tryon(frame_rgb, keypoints_dict, catalog_clothing_type="Tops")
```

## Interface Outputs
- `processed_frame`: Preprocessed `(512, 512, 3)` RGB frame + `transform_info` for exact un-padding back to native camera resolution.
- `person_mask` / `person_alpha`: Foreground person segmentation.
- `upper_clothing_mask` / `upper_agnostic_image`: Masked upper garment region.
- `lower_clothing_mask` / `lower_agnostic_image`: Masked lower garment region.
- `full_clothing_mask` / `full_agnostic_image`: Full-body outfit mask (active for one-piece garments/dresses/galabeyas).
- `preserve_mask`: Identity-critical regions (`face`, `hair`, `neck`, `hands`, `bare skin`, `shoes`).
- `garment_structure`: Detected outfit layout (`"one_piece"`, `"two_piece"`, or `"upper_only"`).

## Running & Tests
```bash
pytest 02_Image_Processing/tests -v
python 02_Image_Processing/evaluate_experiments.py
python 02_Image_Processing/run_custom_images.py --input-dir path/to/images --save-masks
```
