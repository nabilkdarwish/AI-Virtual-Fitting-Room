"""Thread-safe background webcam capture service with instant start/stop and auto-release."""

from __future__ import annotations

import atexit
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraSnapshot:
    """Immutable frame snapshot from the background webcam capture thread."""

    frame_bgr: np.ndarray | None
    frame_id: int
    timestamp: float
    is_running: bool
    resolution: tuple[int, int]
    last_error: str | None


class CameraStreamService:
    """
    Background daemon camera capture manager.

    Decouples OpenCV VideoCapture I/O from Streamlit's UI render cycle so:
    - Clicking Start Mirror opens the webcam immediately (never blocking the rest of the page).
    - Users can browse garments, drag fit sliders, and switch modes live while streaming.
    - Closing the browser tab auto-releases `/dev/video0` after `idle_timeout_sec`.
    """

    def __init__(
        self,
        default_width: int = 640,
        default_height: int = 480,
        default_fps: int = 20,
        idle_timeout_sec: float = 40.0,
    ) -> None:
        self._default_width = int(default_width)
        self._default_height = int(default_height)
        self._default_fps = int(default_fps)
        self._idle_timeout_sec = float(idle_timeout_sec)

        self._lock = threading.RLock()
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._frame_id: int = 0
        self._last_frame_ts: float = 0.0
        self._last_consumer_ts: float = 0.0
        self._resolution: tuple[int, int] = (default_width, default_height)
        self._active_index: int = 0
        self._last_error: str | None = None

        atexit.register(self.stop)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._cap is not None
                and self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def _open_capture(self, preferred_index: int) -> tuple[cv2.VideoCapture | None, int, str | None]:
        candidates = [preferred_index] + [i for i in (0, 1, 2) if i != preferred_index]
        backends: list[int | None]
        if os.name == "nt":
            backends = [cv2.CAP_DSHOW, None]
        else:
            backends = [cv2.CAP_V4L2, None]

        errors: list[str] = []
        for idx in candidates:
            for backend in backends:
                cap = (
                    cv2.VideoCapture(idx, backend)
                    if backend is not None
                    else cv2.VideoCapture(idx)
                )
                if not cap.isOpened():
                    cap.release()
                    continue

                # Configure low-latency capture
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._default_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._default_height)
                cap.set(cv2.CAP_PROP_FPS, self._default_fps)

                # Confirm we can actually read a valid non-empty frame
                ok, test_frame = False, None
                for _ in range(5):
                    ok, test_frame = cap.read()
                    if ok and test_frame is not None and test_frame.size > 0:
                        break
                    time.sleep(0.03)

                if ok and test_frame is not None and test_frame.size > 0:
                    return cap, idx, None
                errors.append(f"index {idx} opened but returned empty frames")
                cap.release()

        detail = "; ".join(errors) if errors else "no accessible camera device found"
        return None, preferred_index, f"Unable to access laptop webcam ({detail})."

    def start(self, camera_index: int = 0) -> tuple[bool, str | None]:
        """Start background webcam capture if not already running."""
        with self._lock:
            self._last_consumer_ts = time.monotonic()
            if self.is_running and self._active_index == camera_index:
                return True, None
            self.stop()

            cap, opened_idx, err = self._open_capture(camera_index)
            if cap is None:
                self._last_error = err
                return False, err

            # Grab an initial frame immediately so first UI render never sees blank black
            ok, first_frame = cap.read()
            if ok and first_frame is not None and first_frame.size > 0:
                self._latest_frame = first_frame
                self._frame_id += 1
                self._last_frame_ts = time.monotonic()
                self._resolution = (int(first_frame.shape[1]), int(first_frame.shape[0]))
            else:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self._default_width)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self._default_height)
                self._resolution = (w, h)

            self._cap = cap
            self._active_index = opened_idx
            self._last_error = None
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._capture_loop,
                name="AtelierCameraStream",
                daemon=True,
            )
            self._thread.start()
            return True, None

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            with self._lock:
                cap = self._cap
                idle_elapsed = time.monotonic() - self._last_consumer_ts
            if cap is None:
                break
            if idle_elapsed > self._idle_timeout_sec:
                # Auto-release webcam cleanly if browser tab closed
                self._release_internal(error=None)
                break

            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                consecutive_failures = 0
                with self._lock:
                    self._latest_frame = frame
                    self._frame_id += 1
                    self._last_frame_ts = time.monotonic()
                    self._resolution = (int(frame.shape[1]), int(frame.shape[0]))
                # Gentle pacing keeps CPU & laptop fans cool without noticeable latency
                time.sleep(0.035)
            else:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    self._release_internal(error="Webcam stream disconnected.")
                    break
                time.sleep(0.03)

    def _release_internal(self, error: str | None) -> None:
        with self._lock:
            self._stop_event.set()
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            if error is not None:
                self._last_error = error

    def stop(self) -> None:
        """Stop background capture and release the webcam device immediately."""
        self._stop_event.set()
        thread_ref: threading.Thread | None = None
        with self._lock:
            thread_ref = self._thread
        if thread_ref is not None and thread_ref.is_alive() and thread_ref is not threading.current_thread():
            thread_ref.join(timeout=1.5)
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._thread = None
            self._latest_frame = None

    def read_latest(self) -> CameraSnapshot:
        """Return the latest captured BGR frame without blocking."""
        with self._lock:
            self._last_consumer_ts = time.monotonic()
            frame_copy = self._latest_frame.copy() if self._latest_frame is not None else None
            return CameraSnapshot(
                frame_bgr=frame_copy,
                frame_id=self._frame_id,
                timestamp=self._last_frame_ts,
                is_running=self.is_running,
                resolution=self._resolution,
                last_error=self._last_error,
            )
