"""PyTorch VTON neural architecture (`TryOnRefinerUNet`) and checkpoint loader (`model_loader.py`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .model_config import DEFAULT_MODEL_CONFIG, ModelConfig
except ImportError:
    from model_config import DEFAULT_MODEL_CONFIG, ModelConfig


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
    """Residual block using GroupNorm (batch-size invariant for live single-frame inference) + SiLU + SE."""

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
    """Compact Real-Time Residual Attention Composition U-Net for Virtual Try-On.

    Inputs (10 channels):
        [agnostic_rgb (3), warped_garment_rgb (3), warped_alpha (1),
         agnostic_mask (1), preserve_mask (1), person_mask (1)]
    Outputs:
        - `composed_rgb` (3 ch, [0, 1]): `comp_mask * warped_rgb + (1 - comp_mask) * rendered_rgb`
        - `rendered_rgb` (3 ch, [0, 1]): neural fold/lighting/collar synthesis
        - `comp_mask` (1 ch, [0, 1]): learned soft texture preservation mask
    """

    def __init__(
        self,
        in_channels: int = 10,
        base_channels: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        c = base_channels
        self.in_channels = in_channels
        self.base_channels = base_channels

        # 4-level Encoder
        self.enc1 = _ResBlock(in_channels, c, dropout=0.0, use_se=False)
        self.down1 = nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1, bias=False)
        self.enc2 = _ResBlock(c * 2, c * 2, dropout=dropout * 0.35)
        self.down2 = nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1, bias=False)
        self.enc3 = _ResBlock(c * 4, c * 4, dropout=dropout * 0.65)
        self.down3 = nn.Conv2d(c * 4, c * 6, kernel_size=4, stride=2, padding=1, bias=False)
        self.enc4 = _ResBlock(c * 6, c * 6, dropout=dropout)
        self.down4 = nn.Conv2d(c * 6, c * 8, kernel_size=4, stride=2, padding=1, bias=False)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            _ResBlock(c * 8, c * 8, dropout=dropout),
            _ResBlock(c * 8, c * 8, dropout=dropout),
        )

        # 4-level Bilinear Decoder (avoids transposed-conv checkerboard artifacts)
        self.dec4 = _ResBlock(c * 8 + c * 6, c * 6, dropout=dropout)
        self.dec3 = _ResBlock(c * 6 + c * 4, c * 4, dropout=dropout * 0.65)
        self.dec2 = _ResBlock(c * 4 + c * 2, c * 2, dropout=dropout * 0.35)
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
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        b = self.bottleneck(self.down4(e4))

        d4 = self.dec4(
            torch.cat(
                [F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4],
                dim=1,
            )
        )
        d3 = self.dec3(
            torch.cat(
                [F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3],
                dim=1,
            )
        )
        d2 = self.dec2(
            torch.cat(
                [F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2],
                dim=1,
            )
        )
        d1 = self.dec1(
            torch.cat(
                [F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1],
                dim=1,
            )
        )

        raw = self.out_head(d1)
        rendered_rgb = (torch.tanh(raw[:, :3]) + 1.0) * 0.5
        comp_mask = torch.sigmoid(raw[:, 3:4]) * warped_alpha
        composed_rgb = comp_mask * warped_rgb_01 + (1.0 - comp_mask) * rendered_rgb
        return composed_rgb, rendered_rgb, comp_mask


@dataclass
class LoadedModelHandle:
    """Metadata and live PyTorch module handle returned by `ModelLoader`."""

    model_id: str
    model: nn.Module
    device: str
    use_fp16: bool
    input_size: int
    base_channels: int
    param_count: int
    checkpoint_path: Path | None
    checkpoint_size_mb: float
    best_epoch: int | None = None
    training_metrics: dict[str, Any] = field(default_factory=dict)


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve 'auto'/'cuda'/'cpu' safely against live PyTorch CUDA availability."""
    req = requested_device.strip().lower()
    if req == "cpu":
        return "cpu"
    if req in ("auto", "cuda"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported device: {requested_device!r}. Expected 'auto', 'cuda', or 'cpu'.")


class ModelLoader:
    """Loads verified local PyTorch VTON checkpoints onto GPU or CPU."""

    def __init__(self, config: ModelConfig = DEFAULT_MODEL_CONFIG) -> None:
        self.config = config

    def load_tryon_refiner(
        self,
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
        strict: bool = True,
    ) -> LoadedModelHandle:
        """Load trained `TryOnRefinerUNet` weights from disk and move to target device."""
        ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else Path(self.config.checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Trained VTON checkpoint not found at: {ckpt_path}. "
                "Place `tryon_refiner_best.pt` inside `Models/checkpoints/`."
            )

        target_device = resolve_device(device or self.config.device)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
            base_ch = int(ckpt.get("base_channels", 16))
            input_size = int(ckpt.get("input_size", self.config.input_size))
            best_epoch = ckpt.get("best_epoch")
            metrics = dict(ckpt.get("metrics", {}))
        elif isinstance(ckpt, dict):
            state_dict = ckpt
            base_ch = int(state_dict["enc1.conv1.weight"].shape[0]) if "enc1.conv1.weight" in state_dict else 16
            input_size = int(self.config.input_size)
            best_epoch = None
            metrics = {}
        else:
            raise ValueError(f"Unexpected checkpoint object type: {type(ckpt).__name__}")

        model = TryOnRefinerUNet(in_channels=10, base_channels=base_ch, dropout=0.0)
        model.load_state_dict(state_dict, strict=strict)
        model.to(target_device)
        model.eval()

        param_count = int(sum(p.numel() for p in model.parameters()))
        size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)
        use_fp16 = bool(self.config.use_fp16 and target_device == "cuda")

        return LoadedModelHandle(
            model_id="tryon_refiner",
            model=model,
            device=target_device,
            use_fp16=use_fp16,
            input_size=input_size,
            base_channels=base_ch,
            param_count=param_count,
            checkpoint_path=ckpt_path,
            checkpoint_size_mb=size_mb,
            best_epoch=int(best_epoch) if best_epoch is not None else None,
            training_metrics=metrics,
        )
