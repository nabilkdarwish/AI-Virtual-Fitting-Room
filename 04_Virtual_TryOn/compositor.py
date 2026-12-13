"""Full-resolution camera-space un-padding, seamless compositing, and view presentation (`compositor.py`)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

try:
    from .rendering import RenderedTryOnLayer
    from .tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig
except ImportError:
    from rendering import RenderedTryOnLayer
    from tryon_config import DEFAULT_TRYON_CONFIG, TryOnConfig


@dataclass
class CompositedFrame:
    """Native-resolution camera frame with seamlessly composited virtual try-on output."""

    output_rgb: np.ndarray  # uint8 (src_H, src_W, 3) RGB at exact original camera resolution
    output_bgr: np.ndarray  # uint8 (src_H, src_W, 3) BGR ready for OpenCV/WebRTC/MJPEG
    garment_alpha_full: np.ndarray  # float32 (src_H, src_W) full-res garment coverage mask [0..1]
    latency_ms: float


def unpad_from_square_canvas(
    arr: np.ndarray,
    transform_info: dict[str, int | float] | None,
    src_h: int,
    src_w: int,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """Invert 02_Image_Processing.resize_with_padding cleanly back to exact (src_H, src_W)."""
    if not transform_info:
        if arr.shape[:2] == (src_h, src_w):
            return arr
        return cv2.resize(arr, (src_w, src_h), interpolation=interpolation)

    h_c, w_c = arr.shape[:2]
    pad_l = int(transform_info.get("pad_left", 0))
    pad_t = int(transform_info.get("pad_top", 0))
    rw = int(transform_info.get("resized_width", w_c))
    rh = int(transform_info.get("resized_height", h_c))

    x0 = max(0, min(w_c - 1, pad_l))
    y0 = max(0, min(h_c - 1, pad_t))
    x1 = max(x0 + 1, min(w_c, pad_l + rw))
    y1 = max(y0 + 1, min(h_c, pad_t + rh))
    cropped = arr[y0:y1, x0:x1]
    if cropped.shape[:2] == (src_h, src_w):
        return cropped
    return cv2.resize(cropped, (src_w, src_h), interpolation=interpolation)


class TryOnCompositor:
    """Composites working-resolution try-on layers cleanly onto full-resolution camera frames."""

    def __init__(self, config: TryOnConfig = DEFAULT_TRYON_CONFIG) -> None:
        self.config = config
        self._prev_rgb_f: np.ndarray | None = None
        self._prev_alpha: np.ndarray | None = None

    def reset_temporal_state(self) -> None:
        self._prev_rgb_f = None
        self._prev_alpha = None

    def composite(
        self,
        original_rgb: np.ndarray,
        rendered_layer: RenderedTryOnLayer,
        transform_info: dict[str, int | float] | None = None,
        *,
        apply_temporal_polish: bool = False,
    ) -> CompositedFrame:
        """Un-pad rendered garment back to native camera resolution while preserving 100% crisp face/room."""
        t0 = time.perf_counter()
        src_h, src_w = original_rgb.shape[:2]

        # 1. Un-pad rendered RGB & effective alpha back to native camera resolution (ZERO black bars!)
        full_rendered_rgb = unpad_from_square_canvas(
            rendered_layer.rendered_rgb,
            transform_info=transform_info,
            src_h=src_h,
            src_w=src_w,
            interpolation=cv2.INTER_LINEAR,
        )
        full_alpha = np.clip(
            unpad_from_square_canvas(
                rendered_layer.effective_alpha.astype(np.float32),
                transform_info=transform_info,
                src_h=src_h,
                src_w=src_w,
                interpolation=cv2.INTER_LINEAR,
            ),
            0.0,
            1.0,
        ).astype(np.float32)

        # Restrict feathering, temporal polish & alpha compositing strictly to the garment ROI (<3 ms!)
        row_any = np.any(full_alpha > 0.01, axis=1)
        col_any = np.any(full_alpha > 0.01, axis=0)
        if not np.any(row_any) or not np.any(col_any):
            out_rgb = original_rgb.copy()
            return CompositedFrame(
                output_rgb=out_rgb,
                output_bgr=cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR),
                garment_alpha_full=full_alpha,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        r_idx = np.flatnonzero(row_any)
        c_idx = np.flatnonzero(col_any)
        pad = max(4, int(self.config.compositor_edge_feather_px) + 2)
        y0, y1 = max(0, int(r_idx[0]) - pad), min(src_h, int(r_idx[-1]) + pad + 1)
        x0, x1 = max(0, int(c_idx[0]) - pad), min(src_w, int(c_idx[-1]) + pad + 1)

        roi_alpha = full_alpha[y0:y1, x0:x1]
        fk = int(self.config.compositor_edge_feather_px)
        if fk >= 3:
            fk = fk | 1
            soft_a = cv2.GaussianBlur(roi_alpha, (fk, fk), 0.7)
            roi_alpha = np.minimum(soft_a, roi_alpha).astype(np.float32)
            full_alpha[y0:y1, x0:x1] = roi_alpha

        # 3. Optional subtle garment-only temporal polish inside ROI (never smears face/room!)
        cloth_roi = full_rendered_rgb[y0:y1, x0:x1].astype(np.float32)
        t_alpha = float(np.clip(self.config.compositor_temporal_alpha, 0.2, 1.0))
        if (
            apply_temporal_polish
            and t_alpha < 0.999
            and self._prev_rgb_f is not None
            and self._prev_alpha is not None
            and self._prev_rgb_f.shape == (src_h, src_w, 3)
        ):
            prev_roi = self._prev_rgb_f[y0:y1, x0:x1]
            prev_a_roi = self._prev_alpha[y0:y1, x0:x1]
            overlap = np.minimum(roi_alpha, prev_a_roi)
            diff_l1 = np.mean(np.abs(cloth_roi - prev_roi), axis=2)
            calm = np.clip(1.0 - (diff_l1 - 8.0) / 28.0, 0.0, 1.0)
            w_prev = ((1.0 - t_alpha) * overlap * calm)[:, :, None]
            cloth_roi = cloth_roi * (1.0 - w_prev) + prev_roi * w_prev

        if apply_temporal_polish:
            if self._prev_rgb_f is None or self._prev_rgb_f.shape != (src_h, src_w, 3):
                self._prev_rgb_f = full_rendered_rgb.astype(np.float32)
            else:
                self._prev_rgb_f[y0:y1, x0:x1] = cloth_roi
            self._prev_alpha = full_alpha

        # 4. Seamless alpha composition strictly inside ROI onto 100%-native crisp original pixels
        out_rgb = original_rgb.copy()
        a3 = roi_alpha[:, :, None]
        orig_roi = original_rgb[y0:y1, x0:x1].astype(np.float32)
        out_rgb[y0:y1, x0:x1] = np.clip(orig_roi * (1.0 - a3) + cloth_roi * a3, 0.0, 255.0).astype(np.uint8)
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

        return CompositedFrame(
            output_rgb=out_rgb,
            output_bgr=out_bgr,
            garment_alpha_full=full_alpha,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    @staticmethod
    def build_view(
        original_bgr: np.ndarray,
        tryon_bgr: np.ndarray,
        mode: str = "mirror",
        split_ratio: float = 0.5,
    ) -> np.ndarray:
        """Build final display frame: 'mirror' (full), 'split' (before/after wipe), or 'side_by_side'."""
        m = mode.strip().lower()
        if m == "split":
            h, w = tryon_bgr.shape[:2]
            orig = (
                original_bgr
                if original_bgr.shape[:2] == (h, w)
                else cv2.resize(original_bgr, (w, h), interpolation=cv2.INTER_AREA)
            )
            cut = int(np.clip(round(w * split_ratio), 1, w - 1))
            canvas = tryon_bgr.copy()
            canvas[:, :cut] = orig[:, :cut]
            cv2.line(canvas, (cut, 0), (cut, h - 1), (120, 235, 195), 2, cv2.LINE_AA)
            cv2.putText(canvas, "BEFORE", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(
                canvas, "VIRTUAL TRY-ON", (cut + 14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 245, 195), 2, cv2.LINE_AA
            )
            return canvas

        if m == "side_by_side":
            h, w = tryon_bgr.shape[:2]
            orig = (
                original_bgr
                if original_bgr.shape[:2] == (h, w)
                else cv2.resize(original_bgr, (w, h), interpolation=cv2.INTER_AREA)
            )
            left = orig.copy()
            right = tryon_bgr.copy()
            cv2.putText(left, "Original Camera", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2, cv2.LINE_AA)
            cv2.putText(right, "Virtual Fitting Room", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 245, 195), 2, cv2.LINE_AA)
            return cv2.hconcat([left, right])

        # Default: full clean virtual mirror
        return tryon_bgr
