"""Thread-safe fitting-room session state manager (`session_manager.py`)."""

from __future__ import annotations

import copy
import threading
import time
import uuid
from dataclasses import dataclass, field, fields
from typing import Any

VALID_SOURCES = frozenset({"webcam", "adult_photo", "kids_photo", "uploaded"})
VALID_VIEWS = frozenset({"mirror", "split", "side_by_side"})
VALID_RENDER_MODES = frozenset({"ai", "fast"})
VALID_CATEGORIES = ("All", "Men", "Women", "Boys", "Girls")
VALID_CLOTHING_TYPES = ("All", "Tops", "Bottoms", "Dresses", "Other")
MAX_COLOR_LEN = 40
MAX_TEXT_LEN = 300

# fields a client is allowed to change (telemetry & identity are owned by the backend only).
CLIENT_MUTABLE_FIELDS = frozenset(
    {
        "view_mode",
        "split_ratio",
        "render_mode",
        "fullscreen_mirror",
        "filter_category",
        "filter_clothing_type",
        "filter_color",
        "filter_hd_only",
    }
)


def _canonical_choice(value: Any, choices: tuple[str, ...], name: str) -> str:
    """Case-insensitively map `value` onto one of `choices` (raises ValueError otherwise)."""
    text = str(value).strip().casefold()
    for c in choices:
        if c.casefold() == text:
            return c
    raise ValueError(f"Invalid {name}: {value!r}. Expected one of {list(choices)}.")


@dataclass
class SessionState:
    """Complete live fitting-room state synchronized between backend engine and UI."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    mirror_running: bool = False
    source_mode: str = "webcam"  # "webcam" | "adult_photo" | "kids_photo" | "uploaded"
    camera_available: bool = True
    camera_error: str | None = None

    # simultaneous Outfit slots (single Top, single Bottom, or Full Outfit Top+Bottom)
    top_id: str | None = "HDM_W01"
    bottom_id: str | None = None

    # display & rendering controls
    view_mode: str = "mirror"  # "mirror" | "split" | "side_by_side"
    split_ratio: float = 0.50
    render_mode: str = "ai"  # "ai" (CUDA FP16) | "fast" (Geometric CPU)
    fullscreen_mirror: bool = False

    # active catalog filter context (used for Next / Prev & voice commands)
    filter_category: str = "All"
    filter_clothing_type: str = "All"
    filter_color: str = "All"
    filter_hd_only: bool = True

    # live telemetry (updated truthfully by LiveMirrorService)
    person_detected: bool = False
    active_engine_mode: str = "idle"
    device_used: str = "auto"
    precision_used: str = "fp16"
    live_fps: float = 0.0
    total_latency_ms: float = 0.0
    peak_vram_mb: float = 0.0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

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
            "live_fps": round(float(self.live_fps), 1),
            "total_latency_ms": round(float(self.total_latency_ms), 1),
            "peak_vram_mb": round(float(self.peak_vram_mb), 1),
            "stage_timings_ms": {k: round(float(v), 2) for k, v in self.stage_timings_ms.items()},
            "last_voice_transcript": self.last_voice_transcript,
            "last_voice_action": self.last_voice_action,
            "updated_at": self.updated_at,
        }


_FIELD_NAMES = frozenset(f.name for f in fields(SessionState))


class SessionManager:
    """Thread-safe controller for the active Virtual Fitting Room session state.

    Every write goes through `update()` which validates values, so the engine worker,
    REST handlers, WebSocket handlers and voice commands can never store an invalid state.
    """

    def __init__(self, default_top_id: str | None = "HDM_W01") -> None:
        self._lock = threading.RLock()
        self._state = SessionState(top_id=default_top_id)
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
        """Return an independent deep copy (safe to read without holding the lock)."""
        with self._lock:
            return copy.deepcopy(self._state)

    @staticmethod
    def _validate(key: str, val: Any) -> Any:
        if key == "source_mode":
            if val not in VALID_SOURCES:
                raise ValueError(f"Invalid source_mode: {val!r}")
        elif key == "view_mode":
            if val not in VALID_VIEWS:
                raise ValueError(f"Invalid view_mode: {val!r}")
        elif key == "render_mode":
            if val not in VALID_RENDER_MODES:
                raise ValueError(f"Invalid render_mode: {val!r}")
        elif key == "split_ratio":
            try:
                f = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid split_ratio: {val!r}") from exc
            if f != f:  # naN
                raise ValueError("Invalid split_ratio: NaN")
            val = float(max(0.10, min(0.90, f)))
        elif key == "filter_category":
            val = _canonical_choice(val, VALID_CATEGORIES, "filter_category")
        elif key == "filter_clothing_type":
            val = _canonical_choice(val, VALID_CLOTHING_TYPES, "filter_clothing_type")
        elif key == "filter_color":
            text = str(val).strip()
            if not text or text.casefold() == "all":
                text = "All"
            if len(text) > MAX_COLOR_LEN:
                raise ValueError("filter_color is too long.")
            val = text
        elif key in ("mirror_running", "fullscreen_mirror", "filter_hd_only", "camera_available"):
            val = bool(val)
        elif key in ("last_voice_transcript", "last_voice_action"):
            val = str(val)[:MAX_TEXT_LEN]
        return val

    def update(self, **kwargs: Any) -> dict[str, Any]:
        """Atomically validate and apply all changes (all-or-nothing)."""
        with self._lock:
            clean: dict[str, Any] = {}
            for key, val in kwargs.items():
                if key not in _FIELD_NAMES or key in ("session_id", "updated_at"):
                    continue
                clean[key] = self._validate(key, val)
            for key, val in clean.items():
                setattr(self._state, key, val)
            self._state.updated_at = time.time()
            self._version += 1
            return self.snapshot()

    def update_client_view(self, **kwargs: Any) -> dict[str, Any]:
        """Apply only the client-mutable view / filter fields."""
        allowed = {k: v for k, v in kwargs.items() if k in CLIENT_MUTABLE_FIELDS and v is not None}
        return self.update(**allowed)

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
    ) -> dict[str, Any]:
        with self._lock:
            self._state.person_detected = bool(person_detected)
            self._state.active_engine_mode = str(active_engine_mode)
            self._state.device_used = str(device_used)
            self._state.precision_used = str(precision_used)
            self._state.live_fps = float(live_fps)
            self._state.total_latency_ms = float(total_latency_ms)
            self._state.peak_vram_mb = float(peak_vram_mb)
            self._state.stage_timings_ms = dict(stage_timings_ms or {})
            self._state.updated_at = time.time()
            return self.snapshot()

    def reset_outfit(self) -> dict[str, Any]:
        return self.update(top_id=None, bottom_id=None)
