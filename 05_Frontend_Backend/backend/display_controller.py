"""Laptop display mode and lookbook snapshot controller (`display_controller.py`)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .application_config import DEFAULT_APP_CONFIG, AppConfig
except ImportError:
    from application_config import DEFAULT_APP_CONFIG, AppConfig


class DisplayController:
    """Manages laptop mirror layout preferences and high-resolution snapshot capture."""

    def __init__(self, config: AppConfig = DEFAULT_APP_CONFIG) -> None:
        self.config = config
        self.snapshots_dir = Path(config.snapshots_dir)

    def save_snapshot(
        self,
        frame_bgr: np.ndarray,
        garment_ids: list[str] | None = None,
        view_mode: str = "mirror",
    ) -> dict[str, Any]:
        """Persist a crisp PNG fitting-room snapshot and return its public metadata."""
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        tag = "_".join(garment_ids or ["mirror"])
        safe_tag = "".join(ch for ch in tag if ch.isalnum() or ch in ("_", "-"))[:40] or "mirror"
        filename = f"look_{ts}_{safe_tag}_{view_mode}.png"
        out_path = self.snapshots_dir / filename
        cv2.imwrite(str(out_path), frame_bgr)
        return {
            "filename": filename,
            "url": f"/api/snapshots/{filename}",
            "garment_ids": list(garment_ids or []),
            "view_mode": view_mode,
            "created_at": time.time(),
            "width": int(frame_bgr.shape[1]),
            "height": int(frame_bgr.shape[0]),
        }

    def list_snapshots(self, limit: int = 20) -> list[dict[str, Any]]:
        """List saved lookbook snapshots sorted newest-first."""
        if not self.snapshots_dir.exists():
            return []
        files = sorted(
            (p for p in self.snapshots_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[: max(1, int(limit))]
        return [
            {
                "filename": p.name,
                "url": f"/api/snapshots/{p.name}",
                "size_kb": round(p.stat().st_size / 1024.0, 1),
                "created_at": p.stat().st_mtime,
            }
            for p in files
        ]

    def resolve_snapshot_path(self, filename: str) -> Path | None:
        """Safely resolve a snapshot filename strictly inside snapshots_dir (prevents path traversal)."""
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name:
            return None
        cand = (self.snapshots_dir / safe_name).resolve()
        try:
            cand.relative_to(self.snapshots_dir.resolve())
        except ValueError:
            return None
        return cand if cand.is_file() else None

    def delete_snapshot(self, filename: str) -> bool:
        """Delete a saved snapshot safely if it exists inside snapshots_dir."""
        target = self.resolve_snapshot_path(filename)
        if target is None:
            return False
        target.unlink(missing_ok=True)
        return True

    def get_display_presets(self) -> list[dict[str, Any]]:
        """Describe supported laptop mirror and holographic display modes."""
        return [
            {
                "id": "mirror",
                "label": "Full Mirror",
                "description": "Single native-resolution smart fitting mirror.",
            },
            {
                "id": "split",
                "label": "Split Before/After",
                "description": "Interactive wipe comparing original frame and virtual try-on.",
            },
            {
                "id": "side_by_side",
                "label": "Side by Side",
                "description": "Dual comparison view: original camera next to virtual try-on.",
            },
            {
                "id": "hologram",
                "label": "Holographic 4-Way",
                "description": "Pepper's Ghost 4-orientation dark-stage holographic mirror output.",
            },
        ]
