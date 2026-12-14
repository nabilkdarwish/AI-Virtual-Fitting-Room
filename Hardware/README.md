# Hardware & Operating Setup

The system runs as a **standalone laptop application** relying solely on built-in hardware, eliminating external projectors, external camera rigs, and DMX lighting controls for reliable portability and live defense presentation.

## Hardware Requirements

| Component | Recommended Specification | System Role |
| :--- | :--- | :--- |
| **Laptop** | Intel Core i5/i7 or AMD Ryzen 5/7 + NVIDIA GPU (CUDA optional, recommended for FP16 acceleration) | Executes the 5-stage computer vision, segmentation, AI refinement, warping, and web server pipeline. |
| **Built-in Webcam** | 720p or 1080p @ 30 FPS (`Device Index: 0`) | Captures live user pose and silhouette frames. |
| **Laptop Display** | 1080p (Full HD) or higher | Displays the interactive fitting room UI, catalog, and Fullscreen Mirror view. |
| **Built-in Microphone** | Integrated laptop mic | Captures bilingual English/Arabic voice commands for hands-free navigation. |

## Presentation Setup Guidelines
- Stand approximately **1.0 to 1.5 meters** from the laptop camera so the upper body (and full body when testing trousers or galabeyas/dresses) fits comfortably inside the frame.
- Place the laptop on a level table around chest/waist height in evenly lit indoor room conditions.
