"""
Trained PyTorch Real-Time Neural Try-On Refiner (CP-VTON / HR-VITON Composition U-Net).

Architecture:
- 10-channel input (256x256):
    [agnostic_rgb (3), warped_garment_rgb (3), warped_alpha (1),
     agnostic_mask (1), preserve_mask (1), person_mask (1)]
- Residual GroupNorm + SiLU + Squeeze-and-Excitation (SE) Attention U-Net with Dropout2d regularization
  (GroupNorm guarantees zero batch-stat drift between mini-batch training and single-frame live inference).
- 4-channel output:
    - rendered_rgb (3 ch): realistic folds, lighting, collar-to-neck transition, and old-shirt erasure
    - comp_mask (1 ch): learned soft blending mask combining sharp warped texture with neural synthesis:
        I_hat = comp_mask * I_warped + (1 - comp_mask) * I_rendered
- Strictly preserves face, hair, hands (`preserve_mask`), and room background untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent / "Models" / "checkpoints" / "tryon_refiner_best.pt"
)


if TORCH_AVAILABLE:

    class _SEBlock(nn.Module):
        """Squeeze-and-Excitation channel attention."""

        def __init__(self, channels: int, reduction: int = 8) -> None:
            super().__init__()
            mid = max(8, channels // reduction)
            self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
            self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = F.adaptive_avg_pool2d(x, 1)
            w = F.silu(self.fc1(w))
            w = torch.sigmoid(self.fc2(w))
            return x * w

    class _ResBlock(nn.Module):
        """Residual convolution block with GroupNorm, SiLU, SE attention, and optional Dropout2d."""

        def __init__(
            self,
            in_ch: int,
            out_ch: int,
            dropout: float = 0.0,
            use_se: bool = True,
        ) -> None:
            super().__init__()
            g1 = min(8, out_ch)
            while out_ch % g1 != 0:
                g1 -= 1
            self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(g1, out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(g1, out_ch)
            self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
            self.se = _SEBlock(out_ch) if use_se else nn.Identity()
            self.skip = (
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
                if in_ch != out_ch
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.gn1(self.conv1(x)))
            h = self.drop(h)
            h = self.gn2(self.conv2(h))
            h = self.se(h)
            return F.silu(h + self.skip(x))

    class TryOnRefinerUNet(nn.Module):
        """Compact, real-time Attention U-Net for photorealistic virtual try-on synthesis."""

        def __init__(
            self,
            in_channels: int = 10,
            base_channels: int = 40,
            dropout: float = 0.15,
        ) -> None:
            super().__init__()
            c = base_channels
            self.in_channels = in_channels
            self.base_channels = base_channels

            # Encoder
            self.enc1 = _ResBlock(in_channels, c, dropout=0.0, use_se=False)
            self.down1 = nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1, bias=False)
            self.enc2 = _ResBlock(c * 2, c * 2, dropout=0.05)
            self.down2 = nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1, bias=False)
            self.enc3 = _ResBlock(c * 4, c * 4, dropout=0.10)
            self.down3 = nn.Conv2d(c * 4, c * 6, kernel_size=4, stride=2, padding=1, bias=False)
            self.enc4 = _ResBlock(c * 6, c * 6, dropout=dropout)
            self.down4 = nn.Conv2d(c * 6, c * 8, kernel_size=4, stride=2, padding=1, bias=False)

            # Bottleneck (16x16 for 256x256 input)
            self.bottleneck = nn.Sequential(
                _ResBlock(c * 8, c * 8, dropout=dropout),
                _ResBlock(c * 8, c * 8, dropout=dropout),
            )

            # Decoder (bilinear upsampling avoids checkerboard artifacts)
            self.dec4 = _ResBlock(c * 8 + c * 6, c * 6, dropout=dropout)
            self.dec3 = _ResBlock(c * 6 + c * 4, c * 4, dropout=0.10)
            self.dec2 = _ResBlock(c * 4 + c * 2, c * 2, dropout=0.05)
            self.dec1 = _ResBlock(c * 2 + c, c, dropout=0.0, use_se=False)

            self.out_head = nn.Sequential(
                nn.Conv2d(c, c, kernel_size=3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(c, 4, kernel_size=1),
            )

        def forward(
            self,
            x: torch.Tensor,
            warped_rgb_01: torch.Tensor,
            warped_alpha: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Forward pass.

            Returns `(composed_rgb_01, rendered_rgb_01, comp_mask)` all in `[0, 1]`.
            """
            e1 = self.enc1(x)
            e2 = self.enc2(self.down1(e1))
            e3 = self.enc3(self.down2(e2))
            e4 = self.enc4(self.down3(e3))
            b = self.bottleneck(self.down4(e4))

            d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
            d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
            d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
            d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

            raw = self.out_head(d1)
            rendered_rgb = (torch.tanh(raw[:, :3]) + 1.0) * 0.5
            # Learned blending mask: preserves crisp warped garment logos/patterns where garment exists
            comp_mask = torch.sigmoid(raw[:, 3:4]) * warped_alpha
            composed_rgb = comp_mask * warped_rgb_01 + (1.0 - comp_mask) * rendered_rgb
            return composed_rgb, rendered_rgb, comp_mask


@dataclass
class NeuralRefineResult:
    """Output of neural try-on synthesis."""

    image: np.ndarray  # (H, W, 3) uint8 RGB
    effective_alpha: np.ndarray  # (H, W) float32 in [0, 1]
    comp_mask: np.ndarray  # (H, W) float32
    device_used: str
    latency_ms: float


def build_refiner_input_numpy(
    agnostic_rgb: np.ndarray,
    warped_rgb: np.ndarray,
    warped_alpha: np.ndarray,
    agnostic_mask: np.ndarray,
    preserve_mask: np.ndarray,
    person_mask: np.ndarray,
    size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack and resize the 10-channel input tensor `(10, S, S)` plus `(warped_01, warped_a)`."""
    ag_rgb = cv2.resize(agnostic_rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    wp_rgb = cv2.resize(warped_rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    wp_a = np.clip(
        cv2.resize(warped_alpha.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR),
        0.0,
        1.0,
    )

    def _norm_m(m: np.ndarray | None) -> np.ndarray:
        if m is None:
            return np.zeros((size, size), dtype=np.float32)
        m2 = m[:, :, 0] if m.ndim == 3 else m
        r = cv2.resize(m2.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
        if float(r.max()) > 1.0:
            r = r / 255.0
        return np.clip(r, 0.0, 1.0)

    ag_m = _norm_m(agnostic_mask)
    pr_m = _norm_m(preserve_mask)
    pe_m = _norm_m(person_mask)

    ag_norm = ag_rgb.transpose(2, 0, 1) * 2.0 - 1.0
    wp_norm = wp_rgb.transpose(2, 0, 1) * 2.0 - 1.0
    wp_01 = wp_rgb.transpose(2, 0, 1)
    x = np.concatenate(
        [
            ag_norm,
            wp_norm,
            wp_a[None, :, :],
            ag_m[None, :, :],
            pr_m[None, :, :],
            pe_m[None, :, :],
        ],
        axis=0,
    ).astype(np.float32)
    return x, wp_01.astype(np.float32), wp_a[None, :, :].astype(np.float32)


class NeuralTryOnRefiner:
    """Lazy-loading GPU/CPU inference wrapper around trained `TryOnRefinerUNet` weights."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        prefer_cuda: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.prefer_cuda = bool(prefer_cuda)
        self.model: Any | None = None
        self.device: str = "cpu"
        self.input_size: int = 256
        self.metadata: dict[str, Any] = {}
        self.available: bool = False
        self.note: str = "Checkpoint not found yet."
        self._load_if_present()

    def _load_if_present(self) -> None:
        if not TORCH_AVAILABLE:
            self.note = "PyTorch not installed."
            return
        if not self.checkpoint_path.is_file():
            self.note = f"No trained checkpoint at {self.checkpoint_path.name}"
            return
        try:
            use_cuda = self.prefer_cuda and torch.cuda.is_available()
            self.device = "cuda" if use_cuda else "cpu"
            ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
            base_ch = int(ckpt.get("base_channels", 40))
            self.input_size = int(ckpt.get("input_size", 256))
            self.metadata = dict(ckpt.get("metrics", {}))

            model = TryOnRefinerUNet(in_channels=10, base_channels=base_ch, dropout=0.0)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device)
            model.eval()
            self.model = model
            self.available = True
            val_ssim = self.metadata.get("best_val_ssim")
            ssim_str = f", val SSIM={val_ssim:.3f}" if isinstance(val_ssim, (int, float)) else ""
            self.note = f"Loaded {self.checkpoint_path.name} on {self.device.upper()}{ssim_str}"
        except Exception as exc:
            self.model = None
            self.available = False
            self.note = f"Failed to load checkpoint: {exc}"

    def reload(self) -> bool:
        self._load_if_present()
        return self.available

    def refine(
        self,
        person_rgb: np.ndarray,
        agnostic_rgb: np.ndarray,
        warped_rgb: np.ndarray,
        warped_alpha: np.ndarray,
        agnostic_mask: np.ndarray | None,
        preserve_mask: np.ndarray | None,
        person_mask: np.ndarray | None,
    ) -> NeuralRefineResult | None:
        """Run trained neural try-on synthesis and strictly preserve head, hands, and background."""
        if not self.available or self.model is None or not TORCH_AVAILABLE:
            return None

        import time

        t0 = time.perf_counter()
        h, w = person_rgb.shape[:2]

        x_np, wp_01_np, wp_a_np = build_refiner_input_numpy(
            agnostic_rgb=agnostic_rgb,
            warped_rgb=warped_rgb,
            warped_alpha=warped_alpha,
            agnostic_mask=agnostic_mask,
            preserve_mask=preserve_mask,
            person_mask=person_mask,
            size=self.input_size,
        )
        x_t = torch.from_numpy(x_np[None, ...]).to(self.device)
        wp_t = torch.from_numpy(wp_01_np[None, ...]).to(self.device)
        wa_t = torch.from_numpy(wp_a_np[None, ...]).to(self.device)

        with torch.no_grad():
            if self.device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    comp_t, rendered_t, mask_t = self.model(x_t, wp_t, wa_t)
            else:
                comp_t, rendered_t, mask_t = self.model(x_t, wp_t, wa_t)

        # Upsample learned composition mask & rendered detail layer cleanly to full working resolution (512x512)
        rendered_u8 = cv2.resize(
            np.clip(rendered_t[0].float().cpu().numpy().transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        rendered_full = rendered_u8.astype(np.float32)
        comp_mask_full = np.clip(
            cv2.resize(mask_t[0, 0].float().cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR),
            0.0,
            1.0,
        ).astype(np.float32)

        # Color-Fidelity Preserving Neural Fusion:
        # 1. Keep true garment hue & crisp logos/patterns inside the garment core (prevents out-of-domain
        #    color shift on colorful garments or classroom/room backgrounds).
        # 2. Transfer learned luminance shading & soft edge/collar blending from `rendered_full`.
        wp_full = warped_rgb.astype(np.float32)
        wa_full = np.clip(warped_alpha.astype(np.float32), 0.0, 1.0)

        # Compute bounded luminance shading ratio from the neural generator in CIE LAB space
        wp_lab = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        rd_lab = cv2.cvtColor(rendered_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ratio = np.clip((rd_lab[:, :, 0] + 18.0) / (wp_lab[:, :, 0] + 18.0), 0.78, 1.18)
        l_ratio = cv2.GaussianBlur(l_ratio, (9, 9), 0)
        shaded_lab = wp_lab.copy()
        shaded_lab[:, :, 0] = np.clip(wp_lab[:, :, 0] * (0.65 + 0.35 * l_ratio), 0.0, 255.0)
        shaded_warped = cv2.cvtColor(shaded_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

        # Blend: strong true-color fidelity inside core + learned neural texture/transition at edges
        core_u8 = cv2.erode((wa_full >= 0.5).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        core_f = cv2.GaussianBlur(core_u8.astype(np.float32) / 255.0, (9, 9), 0)
        fidelity_mask = np.clip(np.maximum(comp_mask_full, 0.86 * core_f), 0.0, 1.0)
        cm3 = (fidelity_mask * wa_full)[:, :, None]
        synth_full = cm3 * shaded_warped + (1.0 - cm3) * rendered_full

        # Compute strict edit region anchored to the warped garment (prevents white studio hallucinations outside shirt!)
        def _to_f(m: np.ndarray | None) -> np.ndarray:
            if m is None:
                return np.zeros((h, w), dtype=np.float32)
            m2 = m[:, :, 0] if m.ndim == 3 else m
            if m2.shape[:2] != (h, w):
                m2 = cv2.resize(m2, (w, h), interpolation=cv2.INTER_LINEAR)
            f = m2.astype(np.float32)
            if float(f.max()) > 1.0:
                f = f / 255.0
            return np.clip(f, 0.0, 1.0)

        pr_f = _to_f(preserve_mask)
        pe_f = _to_f(person_mask)

        # Anchor edit zone strictly to warped garment alpha so classroom/room pixels never get studio-inpainted
        edit_zone = wa_full.copy()
        raw_wa_area = float(np.sum(wa_full))
        if float(pe_f.max()) > 0.1 and raw_wa_area > 1e-4:
            pe_u8 = (pe_f >= 0.5).astype(np.uint8) * 255
            raw_overlap = float(np.sum(wa_full * (pe_u8 > 0).astype(np.float32))) / raw_wa_area
            if raw_overlap >= 0.45:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                pe_exp = cv2.GaussianBlur(cv2.dilate(pe_u8, k).astype(np.float32) / 255.0, (9, 9), 0)
                edit_zone = edit_zone * pe_exp

        # Protect head, hair, face, and hands unconditionally
        if float(pr_f.max()) > 0.05:
            pr_u8 = (pr_f >= 0.5).astype(np.uint8) * 255
            pr_u8 = cv2.dilate(pr_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            pr_soft = cv2.GaussianBlur(pr_u8.astype(np.float32) / 255.0, (7, 7), 1.5)
            edit_zone = edit_zone * (1.0 - pr_soft)

        effective_alpha = np.clip(cv2.GaussianBlur(edit_zone, (5, 5), 1.2), 0.0, 1.0).astype(np.float32)
        a3 = effective_alpha[:, :, None]
        out_rgb = np.clip(person_rgb.astype(np.float32) * (1.0 - a3) + synth_full * a3, 0.0, 255.0).astype(np.uint8)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return NeuralRefineResult(
            image=out_rgb,
            effective_alpha=effective_alpha,
            comp_mask=comp_mask_full,
            device_used=self.device,
            latency_ms=latency_ms,
        )
