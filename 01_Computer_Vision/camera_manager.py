"""Laptop webcam and saved video capture manager with safe stream error handling."""

from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np

try:
    from .vision_config import VisionConfig
except ImportError:
    from vision_config import VisionConfig


def _import_cv2():
    try:
        import cv2

        return cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python (cv2) is required to open laptop camera or video files. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc


class CameraManager:
    """
    Manages `cv2.VideoCapture(camera_index)` (default index=0) or video file fallback,
    sets resolution (720p/1080p) and FPS (30), handles dropped reads cleanly,
    and guarantees camera release on exit.
    """

    def __init__(
        self,
        config: VisionConfig | None = None,
        capture: Any | None = None,
    ) -> None:
        self.config = (config or VisionConfig()).validate()
        self._cap = capture
        self._cv2 = None
        self._consecutive_failures = 0
        self._lock = threading.RLock()

    @property
    def is_video_file(self) -> bool:
        return self.config.video_path is not None

    @property
    def is_opened(self) -> bool:
        with self._lock:
            if self._cap is None:
                return False
            is_opened_fn = getattr(self._cap, "isOpened", None)
            return bool(is_opened_fn()) if callable(is_opened_fn) else True

    def open(self) -> CameraManager:
        """Open configured laptop webcam (`index=0`) or saved video source."""
        with self._lock:
            if self._cap is not None:
                return self

            if self.config.video_path is not None and not os.path.exists(
                self.config.video_path
            ):
                raise FileNotFoundError(f"Video file not found: {self.config.video_path}")

            cv2 = _import_cv2()
            self._cv2 = cv2

            if self.config.video_path is not None:
                cap = cv2.VideoCapture(self.config.video_path)
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(
                        f"Failed to open video source: {self.config.video_path}"
                    )
                self._cap = cap
                return self

            backend = getattr(cv2, "CAP_DSHOW", 0) if os.name == "nt" else 0
            cap = (
                cv2.VideoCapture(self.config.camera_index, backend)
                if backend
                else cv2.VideoCapture(self.config.camera_index)
            )
            if not cap.isOpened() and backend:
                cap.release()
                cap = cv2.VideoCapture(self.config.camera_index)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(
                    f"Could not open laptop webcam at index {self.config.camera_index}. "
                    "Verify camera access or pass `--video path/to/video.mp4`."
                )

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.frame_width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.frame_height))
            cap.set(cv2.CAP_PROP_FPS, int(self.config.target_fps))
            self._cap = cap
            self._consecutive_failures = 0
            return self

    def get_actual_resolution(self) -> tuple[int, int]:
        with self._lock:
            if self._cap is None or self._cv2 is None:
                return int(self.config.frame_width), int(self.config.frame_height)
            w = int(
                self._cap.get(self._cv2.CAP_PROP_FRAME_WIDTH) or self.config.frame_width
            )
            h = int(
                self._cap.get(self._cv2.CAP_PROP_FRAME_HEIGHT) or self.config.frame_height
            )
            return w, h

    def get_source_fps(self) -> float:
        with self._lock:
            if self._cap is None or self._cv2 is None:
                return float(self.config.target_fps)
            fps = float(self._cap.get(self._cv2.CAP_PROP_FPS) or 0.0)
            return fps if 1.0 <= fps <= 120.0 else float(self.config.target_fps)

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        """
        Safely read the next raw BGR frame.

        Handles transient dropped frames gracefully and returns `(False, None)` cleanly
        once end-of-video is reached or `max_consecutive_read_failures` is exceeded.
        """
        with self._lock:
            if self._cap is None:
                raise RuntimeError("CameraManager is not opened. Call `.open()` first.")

            ok, frame = self._cap.read()
            if (
                not ok
                and self.is_video_file
                and self.config.loop_video
                and self._cv2 is not None
            ):
                self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()

            if ok and frame is not None:
                self._consecutive_failures = 0
                return True, frame

            self._consecutive_failures += 1
            return False, None

    def should_abort_on_failures(self) -> bool:
        """Return True if live camera reads failed repeatedly beyond configured tolerance."""
        with self._lock:
            return (not self.is_video_file) and (
                self._consecutive_failures >= self.config.max_consecutive_read_failures
            )

    def release(self) -> None:
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None
                    self._consecutive_failures = 0

    def __enter__(self) -> CameraManager:
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
