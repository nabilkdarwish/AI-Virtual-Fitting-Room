"""Laptop display mode and lookbook snapshot controller (`display_controller.py`)."""

from __future__ import annotations

import itertools
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from .application_config import DEFAULT_APP_CONFIG, AppConfig
except ImportError:
    from application_config import DEFAULT_APP_CONFIG, AppConfig

_SNAPSHOT_EXTS = frozenset({".png", ".jpg", ".jpeg"})
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+\.(png|jpg|jpeg)$")


class DisplayController:
    """Manages laptop mirror snapshots (Lookbook) stored safely inside `snapshots_dir`."""

    def __init__(self, config: AppConfig = DEFAULT_APP_CONFIG) -> None:
        self.config = config
        self.snapshots_dir = Path(config.snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._counter = itertools.count(1)
        self._lock = threading.Lock()

    def save_snapshot(
        self,
        frame_bgr: np.ndarray,
        garment_ids: list[str] | None = None,
        view_mode: str = "mirror",
    ) -> dict[str, Any]:
        """Persist a PNG fitting-room snapshot and return its public metadata."""
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim not in (2, 3) or frame_bgr.size == 0:
            raise ValueError("No rendered mirror frame is available to save yet.")
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        tag = "_".join(garment_ids or ["mirror"])
        safe_tag = "".join(ch for ch in tag if ch.isalnum() or ch in ("_", "-"))[:40] or "mirror"
        safe_view = "".join(ch for ch in str(view_mode) if ch.isalnum() or ch == "_")[:16] or "mirror"
        with self._lock:
            # Millisecond timestamp + process counter => unique even for rapid repeated clicks.
            ms = int((time.time() % 1) * 1000)
            filename = f"look_{time.strftime('%Y%m%d_%H%M%S')}_{ms:03d}_{next(self._counter):04d}_{safe_tag}_{safe_view}.png"
            out_path = self.snapshots_dir / filename
            if not cv2.imwrite(str(out_path), frame_bgr):
                raise OSError(f"Could not write snapshot to {out_path}")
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
        entries: list[tuple[float, Path, int]] = []
        for p in self.snapshots_dir.iterdir():
            try:
                if p.is_file() and p.suffix.lower() in _SNAPSHOT_EXTS:
                    st = p.stat()
                    entries.append((st.st_mtime, p, st.st_size))
            except OSError:
                continue  # file deleted while listing
        entries.sort(key=lambda e: (e[0], e[1].name), reverse=True)
        return [
            {
                "filename": p.name,
                "url": f"/api/snapshots/{p.name}",
                "size_kb": round(size / 1024.0, 1),
                "created_at": mtime,
            }
            for mtime, p, size in entries[: max(1, int(limit))]
        ]

    def resolve_snapshot_path(self, filename: str) -> Path | None:
        """Safely resolve a snapshot filename strictly inside snapshots_dir (prevents path traversal)."""
        if not filename or not _SAFE_NAME.match(filename):
            return None
        root = self.snapshots_dir.resolve()
        cand = (root / filename).resolve()
        try:
            cand.relative_to(root)
        except ValueError:
            return None
        return cand if cand.is_file() else None
