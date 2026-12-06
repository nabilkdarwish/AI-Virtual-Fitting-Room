"""Temporal pose smoothing filters (Moving Average, EMA, One-Euro) to reduce jitter."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass
class _OneEuroAxisState:
    x_prev: float
    dx_prev: float
    t_prev: float


class _OneEuroAxisFilter:
    """Lightweight One-Euro low-pass filter on a scalar coordinate stream."""

    def __init__(
        self, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._state: _OneEuroAxisState | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, value: float, timestamp_s: float) -> float:
        if self._state is None:
            self._state = _OneEuroAxisState(
                x_prev=value, dx_prev=0.0, t_prev=timestamp_s
            )
            return value

        dt = max(timestamp_s - self._state.t_prev, 1.0 / 120.0)
        dx = (value - self._state.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._state.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a_x = self._alpha(cutoff, dt)
        x_hat = a_x * value + (1.0 - a_x) * self._state.x_prev

        self._state = _OneEuroAxisState(
            x_prev=x_hat, dx_prev=dx_hat, t_prev=timestamp_s
        )
        return x_hat


class PoseSmoother:
    """
    Reduces landmark jitter across frames for stable garment alignment.

    Supported methods:
    - "moving_average": sliding-window arithmetic mean across last `window_size` frames
    - "ema": Exponential Moving Average with smoothing weight `ema_alpha` in (0, 1]
    - "one_euro": speed-adaptive low-pass filter
    - "none": pass-through
    """

    def __init__(
        self,
        method: str = "moving_average",
        window_size: int = 5,
        ema_alpha: float = 0.35,
        one_euro_min_cutoff: float = 1.2,
        one_euro_beta: float = 0.02,
        one_euro_d_cutoff: float = 1.0,
        max_missing_frames: int = 5,
    ) -> None:
        if method not in ("moving_average", "ema", "one_euro", "none"):
            raise ValueError(f"Unsupported smoother method: {method}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {ema_alpha}")
        if max_missing_frames < 0:
            raise ValueError(
                f"max_missing_frames must be >= 0, got {max_missing_frames}"
            )

        self.method = method
        self.window_size = int(window_size)
        self.ema_alpha = float(ema_alpha)
        self.one_euro_min_cutoff = float(one_euro_min_cutoff)
        self.one_euro_beta = float(one_euro_beta)
        self.one_euro_d_cutoff = float(one_euro_d_cutoff)
        self.max_missing_frames = int(max_missing_frames)

        self._ma_windows: dict[str, deque[tuple[float, float, float]]] = {}
        self._ema_state: dict[str, tuple[float, float, float]] = {}
        self._euro_state: dict[
            str, tuple[_OneEuroAxisFilter, _OneEuroAxisFilter, _OneEuroAxisFilter]
        ] = {}
        self._missing_counts: dict[str, int] = {}

    def reset(self) -> None:
        """Clear all accumulated temporal filter buffers."""
        self._ma_windows.clear()
        self._ema_state.clear()
        self._euro_state.clear()
        self._missing_counts.clear()

    def set_ema_alpha(self, alpha: float) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {alpha}")
        self.ema_alpha = float(alpha)

    def mark_missing(self, present_names: set[str]) -> None:
        """Clear history for landmarks absent for more than `max_missing_frames`."""
        tracked = (
            set(self._ma_windows.keys())
            | set(self._ema_state.keys())
            | set(self._euro_state.keys())
            | set(self._missing_counts.keys())
        )
        for name in tracked:
            if name in present_names:
                self._missing_counts[name] = 0
                continue
            miss = self._missing_counts.get(name, 0) + 1
            if miss > self.max_missing_frames:
                self._ma_windows.pop(name, None)
                self._ema_state.pop(name, None)
                self._euro_state.pop(name, None)
                self._missing_counts.pop(name, None)
            else:
                self._missing_counts[name] = miss

    def smooth(
        self,
        coords_by_name: dict[str, tuple[float, float, float]],
        timestamp_ms: float = 0.0,
    ) -> tuple[dict[str, tuple[float, float, float]], bool]:
        """Smooth normalized `(x, y, z)` coordinates and return `(smoothed_coords, did_smooth)`."""
        self.mark_missing(set(coords_by_name.keys()))

        if (
            self.method == "none"
            or (self.method == "moving_average" and self.window_size == 1)
            or (self.method == "ema" and self.ema_alpha >= 1.0)
        ):
            return dict(coords_by_name), False

        out: dict[str, tuple[float, float, float]] = {}

        if self.method == "moving_average":
            for name, pt in coords_by_name.items():
                buf = self._ma_windows.get(name)
                if buf is None:
                    buf = deque(maxlen=self.window_size)
                    self._ma_windows[name] = buf
                buf.append(pt)
                n = float(len(buf))
                sx = sum(p[0] for p in buf) / n
                sy = sum(p[1] for p in buf) / n
                sz = sum(p[2] for p in buf) / n
                out[name] = (sx, sy, sz)
            return out, True

        if self.method == "ema":
            a = self.ema_alpha
            inv_a = 1.0 - a
            for name, (x, y, z) in coords_by_name.items():
                if name not in self._ema_state:
                    self._ema_state[name] = (x, y, z)
                    out[name] = (x, y, z)
                else:
                    px, py, pz = self._ema_state[name]
                    nx, ny, nz = (
                        a * x + inv_a * px,
                        a * y + inv_a * py,
                        a * z + inv_a * pz,
                    )
                    self._ema_state[name] = (nx, ny, nz)
                    out[name] = (nx, ny, nz)
            return out, True

        # One-Euro velocity-adaptive low-pass filter
        t_s = float(timestamp_ms) / 1000.0
        for name, (x, y, z) in coords_by_name.items():
            if name not in self._euro_state:
                fx = _OneEuroAxisFilter(
                    self.one_euro_min_cutoff, self.one_euro_beta, self.one_euro_d_cutoff
                )
                fy = _OneEuroAxisFilter(
                    self.one_euro_min_cutoff, self.one_euro_beta, self.one_euro_d_cutoff
                )
                fz = _OneEuroAxisFilter(
                    self.one_euro_min_cutoff, self.one_euro_beta, self.one_euro_d_cutoff
                )
                self._euro_state[name] = (fx, fy, fz)
            else:
                fx, fy, fz = self._euro_state[name]
            out[name] = (fx.filter(x, t_s), fy.filter(y, t_s), fz.filter(z, t_s))
        return out, True
