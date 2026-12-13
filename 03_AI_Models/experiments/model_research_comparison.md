# VTON Model Architecture & Hardware Feasibility Study

- **Evaluated GPU:** `Quadro T2000` (3.63 GB usable VRAM, PyTorch `2.14.1+cu132`)
- **Deployment Target:** Continuous Real-Time Laptop Virtual Mirror (upper/lower/full garments across Men, Women, Boys, Girls)

| Model | Architecture Family | Params | Min VRAM (FP16) | Real-Time Mirror? | Verdict on This GPU |
|---|---|---:|---:|:---:|---|
| **TryOnRefinerUNet (Proposed Real-Time Attention Composition U-Net)** | Residual GroupNorm + SE-Attention U-Net (CP-VTON / HR-VITON inspired) | 1.7M | 0.25 GB | Yes | `COMPATIBLE_SELECTED` |
| **VITON-HD (ALIAS Normalization GAN)** | Multi-Scale GAN + Geometric Matching Module (GMM + ALIAS) | 100.5M | 4.50 GB | No | `INCOMPATIBLE_EXCEEDS_VRAM` |
| **CatVTON (Concatenation-Based Lightweight Diffusion VTON)** | Latent Diffusion (SD-1.5 Inpainting backbone, no extra ReferenceNet) | 899.0M | 6.50 GB | No | `INCOMPATIBLE_EXCEEDS_VRAM` |
| **IDM-VTON (SDXL Dual-UNet Try-OnNet + GarmentNet)** | SDXL Latent Diffusion + IP-Adapter + GarmentNet | 3500.0M | 14.00 GB | No | `INCOMPATIBLE_EXCEEDS_VRAM` |
| **Stable Diffusion 1.5 Inpainting (Optional Snapshot Backend)** | Latent Diffusion Inpainting (diffusers) | 860.0M | 3.40 GB | No | `FITS_VRAM_TOO_SLOW_FOR_LIVE` |

## Engineering Justification
1. Heavy diffusion models (**IDM-VTON**, **CatVTON**) require 6.5-14+ GB VRAM and 4-25 seconds per frame, making them impossible to run continuously on a 3.63 GB Quadro T2000 laptop GPU.
2. **VITON-HD** requires ~4.5 GB VRAM at 1024x768 and focuses primarily on female studio poses.
3. **`TryOnRefinerUNet`** (1.70M params, 6.51 MB checkpoint) runs in FP16 at ~30 MB peak VRAM in ~38-44 ms/frame (~23-26 FPS on Quadro T2000), preserves high-resolution garment texture via learned composition masking + LAB lighting harmonization, and protects face/hair/hands via `02_Image_Processing`'s `preserve_mask`.
