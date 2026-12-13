"""Configuration settings for 01_Computer_Vision (Camera, Mirror, Pose & Smoothing)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class VisionConfig:
    """Centralized configuration for laptop webcam capture, MediaPipe Pose, and smoothing."""

    # Laptop webcam capture (Index 0 by default; video_path overrides webcam when set)
    camera_index: int = 0
    video_path: str | None = None
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30
    loop_video: bool = False
    max_consecutive_read_failures: int = 5

    # Preprocessing & mirror orientation
    mirror_flip: bool = True
    convert_to_rgb: bool = True
    include_original_frame: bool = False

    # MediaPipe Pose estimation (33 landmarks)
    model_complexity: int = 1
    min_detection_confidence: float = 0.55
    min_tracking_confidence: float = 0.55
    min_visibility_threshold: float = 0.50
    enable_segmentation: bool = False
    static_image_mode: bool = False
    pose_model_path: str | None = None

    # Temporal smoothing ("moving_average", "ema", "one_euro", "none")
    smoothing_method: str = "moving_average"
    smoothing_window: int = 5
    ema_alpha: float = 0.35
    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.02
    one_euro_d_cutoff: float = 1.0

    # Body continuity & human detection
    max_missing_frames: int = 5
    bbox_padding_norm: float = 0.06
    min_visible_points_for_person: int = 3

    # Display & export
    window_name: str = "Virtual Fitting Room Mirror - Pose & Landmarks"
    show_landmarks: bool = True
    show_skeleton: bool = True
    show_bbox: bool = False
    show_hud: bool = True
    headless: bool = False
    output_dir: str = "outputs"
    save_json_path: str | None = None
    save_video_path: str | None = None

    def validate(self) -> VisionConfig:
        if self.camera_index < 0:
            raise ValueError(f"camera_index must be >= 0, got {self.camera_index}")
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive integers.")
        if self.target_fps <= 0:
            raise ValueError("target_fps must be positive.")
        if self.model_complexity not in (0, 1, 2):
            raise ValueError(
                f"model_complexity must be 0, 1, or 2, got {self.model_complexity}"
            )
        for field_name in (
            "min_detection_confidence",
            "min_tracking_confidence",
            "min_visibility_threshold",
        ):
            val = float(getattr(self, field_name))
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{field_name} must be in [0.0, 1.0], got {val}")
        if self.smoothing_method not in ("moving_average", "ema", "one_euro", "none"):
            raise ValueError(
                f"Unsupported smoothing_method '{self.smoothing_method}'. "
                "Use 'moving_average', 'ema', 'one_euro', or 'none'."
            )
        if self.smoothing_window < 1:
            raise ValueError(
                f"smoothing_window must be >= 1, got {self.smoothing_window}"
            )
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {self.ema_alpha}")
        if self.max_missing_frames < 0:
            raise ValueError(
                f"max_missing_frames must be >= 0, got {self.max_missing_frames}"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_vision_config(config_path: str | Path | None = None) -> VisionConfig:
    """Load `VisionConfig` from optional YAML file or return validated defaults."""
    if config_path is None:
        return VisionConfig().validate()

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    import yaml

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"YAML configuration in {path} must be a key-value mapping.")

    # Support either flat VisionConfig keys or grouped sections
    flat: dict[str, Any] = {}
    if any(k in raw for k in ("source", "pose", "smoothing", "display", "export")):
        src = raw.get("source") or {}
        pose = raw.get("pose") or {}
        sm = raw.get("smoothing") or {}
        disp = raw.get("display") or {}
        exp = raw.get("export") or {}
        flat.update({**src, **pose, **sm, **disp, **exp})
        if "mirror" in src and "mirror_flip" not in flat:
            flat["mirror_flip"] = src["mirror"]
        if "method" in sm and "smoothing_method" not in flat:
            flat["smoothing_method"] = sm["method"]
    else:
        flat.update(raw)

    valid_keys = set(VisionConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in flat.items() if k in valid_keys}
    return VisionConfig(**filtered).validate()
