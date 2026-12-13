"""Thread-safe background webcam service composing 01_Computer_Vision.CameraManager (DRY)."""

from __future__ import annotations

import atexit
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRYON_DIR = PROJECT_ROOT / "04_Virtual_TryOn"
if str(TRYON_DIR) not in sys.path:
    sys.path.insert(0, str(TRYON_DIR))

from module_bridges import load_sibling_module  # noqa: E402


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
    Background daemon camera manager delegating hardware lifecycle to `01_Computer_Vision.CameraManager`.

    Enforces DRY (single owner of webcam open/config/release in Module 01) while adding:
    - Non-blocking background frame capture so UI widgets & catalog stay 100% responsive.
    - Gentle CPU pacing (`0.035s`) so laptop fans stay quiet.
    - Automatic camera release on Stop, `atexit`, or browser idle timeout.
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
        self._cam_manager: Any | None = None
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
                self._cam_manager is not None
                and self._cam_manager.is_opened
                and self._thread is not None
                and self._thread.is_alive()
                and not self._stop_event.is_set()
            )

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def _open_via_cv_module(self, preferred_index: int) -> tuple[Any | None, int, str | None]:
        """Delegate camera opening & configuration to Youssef's 01_Computer_Vision.CameraManager."""
        cam_mod = load_sibling_module("01_Computer_Vision", "camera_manager")
        cfg_mod = load_sibling_module("01_Computer_Vision", "vision_config")
        if cam_mod is None or cfg_mod is None:
            return None, preferred_index, "01_Computer_Vision.CameraManager is unavailable."

        candidates = [preferred_index] + [i for i in (0, 1, 2) if i != preferred_index]
        errors: list[str] = []
        for idx in candidates:
            vcfg = cfg_mod.VisionConfig(
                camera_index=idx,
                frame_width=self._default_width,
                frame_height=self._default_height,
                target_fps=self._default_fps,
                mirror_flip=False,
            )
            mgr = cam_mod.CameraManager(config=vcfg)
            try:
                mgr.open()
                # Tune low-latency buffer on underlying capture handle when supported
                raw_cap = getattr(mgr, "_cap", None)
                if raw_cap is not None:
                    try:
                        raw_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass

                ok, test_frame = False, None
                for _ in range(5):
                    ok, test_frame = mgr.read_frame()
                    if ok and test_frame is not None and test_frame.size > 0:
                        break
                    time.sleep(0.03)

                if ok and test_frame is not None and test_frame.size > 0:
                    return mgr, idx, None
                errors.append(f"camera index {idx} returned empty frames")
                mgr.release()
            except Exception as exc:
                errors.append(f"index {idx}: {exc}")
                mgr.release()

        detail = "; ".join(errors) if errors else "no accessible camera device found"
        return None, preferred_index, f"Unable to access laptop webcam ({detail})."

    def start(self, camera_index: int = 0) -> tuple[bool, str | None]:
        """Start background webcam capture if not already running."""
        with self._lock:
            self._last_consumer_ts = time.monotonic()
            if self.is_running and self._active_index == camera_index:
                return True, None
        # Release any existing camera thread outside _lock so stop() cannot deadlock with _capture_loop.
        self.stop()
        with self._lock:
            self._last_consumer_ts = time.monotonic()
            if self.is_running and self._active_index == camera_index:
                return True, None

            mgr, opened_idx, err = self._open_via_cv_module(camera_index)
            if mgr is None:
                self._last_error = err
                return False, err

            ok, first_frame = mgr.read_frame()
            if ok and first_frame is not None and first_frame.size > 0:
                self._latest_frame = first_frame
                self._frame_id += 1
                self._last_frame_ts = time.monotonic()
                self._resolution = (int(first_frame.shape[1]), int(first_frame.shape[0]))
            else:
                self._resolution = mgr.get_actual_resolution()

            self._cam_manager = mgr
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
        while not self._stop_event.is_set():
            with self._lock:
                mgr = self._cam_manager
                idle_elapsed = time.monotonic() - self._last_consumer_ts
            if mgr is None:
                break
            if idle_elapsed > self._idle_timeout_sec:
                self._release_internal(error=None)
                break

            try:
                ok, frame = mgr.read_frame()
            except Exception as exc:
                self._release_internal(error=f"Webcam read error: {exc}")
                break

            if ok and frame is not None and frame.size > 0:
                with self._lock:
                    self._latest_frame = frame
                    self._frame_id += 1
                    self._last_frame_ts = time.monotonic()
                    self._resolution = (int(frame.shape[1]), int(frame.shape[0]))
                # Gentle pacing keeps laptop CPU & fans cool
                time.sleep(0.035)
            else:
                if mgr.should_abort_on_failures():
                    self._release_internal(error="Webcam stream disconnected.")
                    break
                time.sleep(0.03)

    def _release_internal(self, error: str | None) -> None:
        with self._lock:
            self._stop_event.set()
            if self._cam_manager is not None:
                try:
                    self._cam_manager.release()
                except Exception:
                    pass
                self._cam_manager = None
            if error is not None:
                self._last_error = error

    def stop(self) -> None:
        """Stop background capture and release the webcam via Module 01 immediately."""
        self._stop_event.set()
        thread_ref: threading.Thread | None = None
        with self._lock:
            thread_ref = self._thread
        if thread_ref is not None and thread_ref.is_alive() and thread_ref is not threading.current_thread():
            thread_ref.join(timeout=1.5)
        with self._lock:
            if self._cam_manager is not None:
                try:
                    self._cam_manager.release()
                except Exception:
                    pass
                self._cam_manager = None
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
