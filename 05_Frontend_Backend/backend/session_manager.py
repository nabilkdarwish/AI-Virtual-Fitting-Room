"""Thread-safe fitting-room session state manager (`session_manager.py`)."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


VALID_SOURCES = frozenset({"webcam", "adult_photo", "kids_photo", "uploaded"})
VALID_VIEWS = frozenset({"mirror", "split", "side_by_side", "hologram"})
VALID_RENDER_MODES = frozenset({"ai", "fast"})


@dataclass
class SessionState:
    """Complete live fitting-room state synchronized between backend engine and UI."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    mirror_running: bool = False
    source_mode: str = "webcam"  # "webcam" | "adult_photo" | "kids_photo" | "uploaded"
    camera_available: bool = True
    camera_error: str | None = None

    # Simultaneous Outfit slots (supports single Top, single Bottom, or Full Outfit Top+Bottom!)
    top_id: str | None = "HDM_W01"
    bottom_id: str | None = None
    last_selected_id: str | None = "HDM_W01"

    # Display & rendering controls
    view_mode: str = "mirror"  # "mirror" | "split" | "side_by_side" | "hologram"
    split_ratio: float = 0.50
    render_mode: str = "ai"  # "ai" (CUDA FP16) | "fast" (Geometric CPU)
    fullscreen_mirror: bool = False

    # Active catalog filter context (used for Next / Prev & voice commands)
    filter_category: str = "All"  # All | Men | Women | Boys | Girls
    filter_clothing_type: str = "All"  # All | Tops | Bottoms | Dresses
    filter_color: str = "All"
    filter_hd_only: bool = True

    # Live telemetry & personalization cues (updated truthfully by LiveMirrorService)
    person_detected: bool = False
    active_engine_mode: str = "idle"
    device_used: str = "auto"
    precision_used: str = "fp16"
    ai_available: bool = True
    ai_error: str | None = None
    live_fps: float = 0.0
    total_latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    body_profile: dict[str, Any] = field(default_factory=dict)

    last_voice_transcript: str = ""
    last_voice_action: str = ""
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "mirror_running": self.mirror_running,
            "source_mode": self.source_mode,
            "camera_available": self.camera_available,
            "camera_error": self.camera_error,
            "top_id": self.top_id,
            "bottom_id": self.bottom_id,
            "last_selected_id": self.last_selected_id,
            "view_mode": self.view_mode,
            "split_ratio": round(self.split_ratio, 3),
            "render_mode": self.render_mode,
            "fullscreen_mirror": self.fullscreen_mirror,
            "filter_category": self.filter_category,
            "filter_clothing_type": self.filter_clothing_type,
            "filter_color": self.filter_color,
            "filter_hd_only": self.filter_hd_only,
            "person_detected": self.person_detected,
            "active_engine_mode": self.active_engine_mode,
            "device_used": self.device_used,
            "precision_used": self.precision_used,
            "ai_available": self.ai_available,
            "ai_error": self.ai_error,
            "live_fps": round(self.live_fps, 1),
            "total_latency_ms": round(self.total_latency_ms, 1),
            "peak_vram_mb": round(self.peak_vram_mb, 1),
            "stage_timings_ms": dict(self.stage_timings_ms),
            "body_profile": dict(self.body_profile),
            "last_voice_transcript": self.last_voice_transcript,
            "last_voice_action": self.last_voice_action,
            "updated_at": self.updated_at,
        }


class SessionManager:
    """Thread-safe controller for active Virtual Fitting Room session state."""

    def __init__(self, default_top_id: str | None = "HDM_W01") -> None:
        self._lock = threading.RLock()
        self._state = SessionState(top_id=default_top_id, last_selected_id=default_top_id)
        self._version: int = 1

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = self._state.to_dict()
            data["state_version"] = self._version
            return data

    def get_state(self) -> SessionState:
        with self._lock:
            return SessionState(**self._state.__dict__)

    def update(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            for key, val in kwargs.items():
                if not hasattr(self._state, key):
                    continue
                if key == "source_mode" and val not in VALID_SOURCES:
                    raise ValueError(f"Invalid source_mode: {val!r}")
                if key == "view_mode" and val not in VALID_VIEWS:
                    raise ValueError(f"Invalid view_mode: {val!r}")
                if key == "render_mode" and val not in VALID_RENDER_MODES:
                    raise ValueError(f"Invalid render_mode: {val!r}")
                if key == "split_ratio":
                    val = float(max(0.10, min(0.90, float(val))))
                setattr(self._state, key, val)
            self._state.updated_at = time.time()
            self._version += 1
            return self.snapshot()

    def update_telemetry(
        self,
        *,
        person_detected: bool,
        active_engine_mode: str,
        device_used: str,
        precision_used: str,
        live_fps: float,
        total_latency_ms: float,
        peak_vram_mb: float,
        stage_timings_ms: dict[str, float],
        body_profile: dict[str, Any] | None = None,
        ai_available: bool | None = None,
        ai_error: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._state.person_detected = person_detected
            self._state.active_engine_mode = active_engine_mode
            self._state.device_used = device_used
            self._state.precision_used = precision_used
            self._state.live_fps = live_fps
            self._state.total_latency_ms = total_latency_ms
            self._state.peak_vram_mb = peak_vram_mb
            self._state.stage_timings_ms = dict(stage_timings_ms)
            if body_profile:
                self._state.body_profile = dict(body_profile)
            if ai_available is not None:
                self._state.ai_available = bool(ai_available)
            if ai_error is not None or ai_available is True:
                self._state.ai_error = ai_error
            self._state.updated_at = time.time()
            return self.snapshot()

    def reset_outfit(self) -> dict[str, Any]:
        return self.update(top_id=None, bottom_id=None, last_selected_id=None)
