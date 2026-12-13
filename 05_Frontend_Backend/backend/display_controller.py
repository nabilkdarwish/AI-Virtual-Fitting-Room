"""Laptop display state helpers."""

from __future__ import annotations


class DisplayController:
    VALID_MODES = {"split", "fullscreen", "full_mirror"}

    def __init__(self, fullscreen: bool = False) -> None:
        self.fullscreen = fullscreen
        self.mode = "fullscreen" if fullscreen else "split"
        self.window_name = "AI Virtual Fitting Room"

    def set_mode(self, mode: str) -> dict[str, bool | str]:
        normalized = mode.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized not in self.VALID_MODES:
            raise ValueError(f"Unsupported display mode: {mode}")
        self.mode = normalized
        self.fullscreen = normalized in {"fullscreen", "full_mirror"}
        return {"fullscreen": self.fullscreen, "mode": self.mode}

    def configure_window(self) -> dict[str, bool | str]:
        try:
            import cv2

            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(
                self.window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL,
            )
        except Exception:
            pass
        return {"fullscreen": self.fullscreen, "mode": self.mode}