"""Application facade orchestrating TryOnEngine modes, comparisons, and training analytics."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRYON_DIR = PROJECT_ROOT / "04_Virtual_TryOn"
if str(TRYON_DIR) not in sys.path:
    sys.path.insert(0, str(TRYON_DIR))

from garment_loader import LoadedGarment  # noqa: E402
from tryon_config import TryOnConfig  # noqa: E402
from tryon_engine import TryOnEngine, TryOnResult  # noqa: E402


@dataclass
class ComparisonBundle:
    """Side-by-side comparison across inference engines on the exact same frame & garment."""

    original_rgb: np.ndarray
    fast_warp: TryOnResult
    neural: TryOnResult | None


class TryOnService:
    """Clean domain service isolating UI components from lower-level CV/ML modules."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        self.engine = TryOnEngine(config=TryOnConfig())
        self._lock = threading.RLock()
        self._prepared_key: str = ""
        self._prepared_garment: LoadedGarment | None = None

    @property
    def neural_available(self) -> bool:
        return bool(self.engine.neural_refiner.available)

    def reload_neural_weights(self) -> bool:
        with self._lock:
            return bool(self.engine.neural_refiner.reload())

    def reset_session(self) -> None:
        self.engine.reset_session()

    def get_module_status(self) -> dict[str, dict[str, Any]]:
        return self.engine.get_module_status()

    def prepare_garment(
        self,
        garment_key: str,
        garment_source: Path | np.ndarray,
        clothing_type: str,
        config: TryOnConfig,
    ) -> LoadedGarment:
        """Cache the cutout + anchors of the active garment so live frames run at maximum FPS."""
        full_key = f"{garment_key}|{clothing_type}|{config.bg_removal_method}"
        with self._lock:
            if self._prepared_garment is not None and self._prepared_key == full_key:
                return self._prepared_garment
            loaded = self.engine.garment_loader.load(
                garment_source,
                clothing_type=clothing_type,
                config=config,
            )
            self._prepared_key = full_key
            self._prepared_garment = loaded
            return loaded

    def process_live_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        garment_key: str,
        garment_source: Path | np.ndarray | None,
        clothing_type: str,
        config: TryOnConfig,
        fast_live_seg: bool,
        show_pose: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, TryOnResult | None]:
        """
        Process one webcam BGR frame.

        Always returns a mirrored RGB frame even when no garment is selected yet,
        so Live Mirror starts immediately on click.
        """
        if garment_source is None:
            rgb, pose_vis, _ = self.engine.preview_bgr_frame(
                frame_bgr=frame_bgr,
                mirror_flip=True,
                draw_pose=show_pose,
            )
            return rgb, pose_vis, None

        prepared = self.prepare_garment(garment_key, garment_source, clothing_type, config)
        live_seg = "mediapipe_binary" if fast_live_seg else None
        res = self.engine.process_bgr_frame(
            frame_bgr=frame_bgr,
            garment=prepared,
            clothing_type=clothing_type,
            is_live_video=True,
            return_intermediates=show_pose,
            config=config,
            segmentation_method=live_seg,
        )
        pose_vis = res.intermediates.get("pose_overlay") if show_pose else None
        return res.final_frame, pose_vis, res

    def process_photo(
        self,
        person_rgb: np.ndarray,
        *,
        garment_source: Path | np.ndarray,
        clothing_type: str,
        config: TryOnConfig,
        return_intermediates: bool = False,
    ) -> TryOnResult:
        return self.engine.process_frame(
            frame=person_rgb,
            garment=garment_source,
            clothing_type=clothing_type,
            is_live_video=False,
            return_intermediates=return_intermediates,
            config=config,
        )

    def compare_modes(
        self,
        person_rgb: np.ndarray,
        *,
        garment_source: Path | np.ndarray,
        clothing_type: str,
        base_config: TryOnConfig,
    ) -> ComparisonBundle:
        """Run both Geometric TPS Warp and Trained Neural Refiner on the same photo for comparison."""
        cfg_warp = TryOnConfig(**{**base_config.to_dict(), "engine_mode": "fast_warp"}).validate()
        res_warp = self.engine.process_frame(
            frame=person_rgb,
            garment=garment_source,
            clothing_type=clothing_type,
            is_live_video=False,
            return_intermediates=True,
            config=cfg_warp,
        )
        res_neural: TryOnResult | None = None
        if self.neural_available:
            cfg_neural = TryOnConfig(**{**base_config.to_dict(), "engine_mode": "neural"}).validate()
            res_neural = self.engine.process_frame(
                frame=person_rgb,
                garment=garment_source,
                clothing_type=clothing_type,
                is_live_video=False,
                return_intermediates=False,
                config=cfg_neural,
            )
        return ComparisonBundle(
            original_rgb=person_rgb,
            fast_warp=res_warp,
            neural=res_neural,
        )

    def load_training_report(self) -> dict[str, Any] | None:
        metrics_file = self.project_root / "Research" / "results" / "tryon_refiner_metrics.json"
        if not metrics_file.is_file():
            return None
        try:
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            data["curves_path"] = str(self.project_root / "Research" / "results" / "training_curves.png")
            data["grid_path"] = str(self.project_root / "Research" / "results" / "test_comparison_grid.png")
            return data
        except (OSError, json.JSONDecodeError):
            return None
