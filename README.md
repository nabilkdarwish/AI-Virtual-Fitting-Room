# AI Virtual Fitting Room

> **Course:** ELE 261 - Image Processing | **Faculty of Engineering, New Ismailia National University (NINU)**  
> **Supervisor:** Prof. Dr. Ahmed Magdy

An interactive real-time virtual mirror desktop/web application powered by laptop webcam video, human pose tracking, multiclass body/clothing segmentation, articulated Thin-Plate Spline (TPS) garment warping, and a local `TryOnRefinerUNet` neural refinement model.

The system operates as a standalone software pipeline on a standard laptop (using the built-in webcam, display, and microphone) without requiring external projectors or studio rigs.

---

## Team Division & Module Overview

| Member | Module | Core Responsibilities |
| :--- | :--- | :--- |
| **Youssef Emad Galal** | [`01_Computer_Vision/`](./01_Computer_Vision/) | Webcam video capture, mirror horizontal flip, 33-point MediaPipe pose estimation, person tracking, and joint temporal smoothing. |
| **Mohamed Metwally El-Mogy** | [`02_Image_Processing/`](./02_Image_Processing/) | Frame padding/letterboxing, illumination normalization (CLAHE), multiclass human/clothing segmentation, skin/face preservation masks, and agnostic mask generation. |
| **Mohamed Alaa Mohamed Hosny** | [`03_AI_Models/`](./03_AI_Models/) | Virtual try-on model architecture study, `TryOnRefinerUNet` neural refinement engine (`CUDA FP16` / `CPU FP32` fallback), VRAM management, and quantitative evaluation. |
| **Nabil Khaled Aliwa** *(Team Leader)* | [`04_Virtual_TryOn/`](./04_Virtual_TryOn/) | Garment background isolation and part splitting, anatomical body alignment, 3-part & 12-point TPS warping, LAB lighting/shading transfer, compositing, and end-to-end `VirtualTryOnEngine` integration. |
| **Nour El-Din Hassan Ibrahim** | [`05_Frontend_Backend/`](./05_Frontend_Backend/) | FastAPI HTTP/MJPEG/WebSocket backend, session and outfit state management, English/Arabic voice command parser, display controls, and interactive web UI. |

---

## End-to-End Processing Pipeline

```text
[Laptop Webcam / Static Photo / Uploaded Image]
       |
       v
1. 01_Computer_Vision
   - Capture BGR frame -> mirror flip -> MediaPipe PoseLandmarker (33 keypoints) -> EMA smoothing
       |
       v
2. 02_Image_Processing
   - 512x512 letterbox resize -> CLAHE + bilateral filtering -> Multiclass segmentation
   - Output: person_mask, preserve_mask (face/hair/hands/shoes), upper/lower/full agnostic masks
       |
       v
3. 04_Virtual_TryOn  <-->  03_AI_Models (TryOnRefinerUNet)
   - Isolate flat garment RGBA + split sleeves/legs -> align & warp via TPS / Perspective / Affine
   - Refine fold shading & color fidelity in CIE LAB -> remove protruding old garment edges
   - Un-pad letterbox to original camera resolution and composite in Mirror / Split / Side-by-Side modes
       |
       v
4. 05_Frontend_Backend
   - Stream MJPEG video + WebSocket telemetry to the web studio interface at http://127.0.0.1:8000
```

---

## Repository Structure

```text
AI-Virtual-Fitting-Room/
├── main.py                      # Unified one-click root launcher (web UI + browser auto-open)
├── requirements.txt             # Python dependencies
├── 01_Computer_Vision/          # Webcam capture, pose landmarks, and smoothing
├── 02_Image_Processing/         # Preprocessing, segmentation, agnostic/preserve masks
├── 03_AI_Models/                # TryOnRefinerUNet weights inference & evaluation benchmarks
├── 04_Virtual_TryOn/            # Garment loader, alignment, TPS warping, rendering, compositor
├── 05_Frontend_Backend/         # FastAPI server, voice control, and web frontend
├── Dataset/                     # Catalog metadata and isolated garment assets
├── Models/pretrained/           # Local MediaPipe models (excluded from git)
├── Hardware/                    # Laptop hardware and presentation setup guide
└── Documentation/               # Academic technical reports and study guides
```

---

## Quick Start

### 1. Install Dependencies (Python 3.10 - 3.12 recommended)
```bash
pip install -r requirements.txt
```

### 2. Download Local MediaPipe Models (One-Time Setup)
```bash
python 02_Image_Processing/download_models.py
```
Downloads `selfie_segmenter.tflite`, `selfie_multiclass_256x256.tflite`, and `pose_landmarker_full.task` into `Models/pretrained/`.

### 3. Launch the Application
Run directly from the repository root (`main.py` can also be executed with the Run button in VS Code):
```bash
python main.py
```
The server opens at `http://127.0.0.1:8000`. Pass `--no-browser` to skip launching the browser automatically.

> **Runtime Notes:**
> - **Fast Geometric Mode (`04_Virtual_TryOn`):** Runs purely on CPU without requiring a dedicated GPU.
> - **AI Refiner Mode (`03_AI_Models`):** Uses `TryOnRefinerUNet` (`CUDA FP16` when available, with automatic `CPU FP32` fallback). If local checkpoint weights are absent, the engine automatically switches to the geometric fallback renderer.

---

## Automated Tests

Run all unit, integration, and API tests across all five modules:
```bash
pytest 01_Computer_Vision/tests 02_Image_Processing/tests 03_AI_Models/tests 04_Virtual_TryOn/tests 05_Frontend_Backend/backend/tests -v
```
