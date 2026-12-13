"""Optional HTTP bridge from the Streamlit UI to the FastAPI backend."""

from __future__ import annotations

import binascii
import os
import base64
from typing import Any

import requests
import numpy as np
from PIL import Image, UnidentifiedImageError
import io


class BackendClient:
    def __init__(self, base_url: str | None = None, timeout: float = 2.0) -> None:
        self.base_url = (
            base_url or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
        ).rstrip("/")
        self.timeout = timeout

    def health(self) -> dict[str, Any] | None:
        try:
            response = requests.get(f"{self.base_url}/health", timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return None

    def create_session(self) -> dict[str, Any] | None:
        try:
            response = requests.post(
                f"{self.base_url}/api/sessions",
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return None

    def update_session(
        self,
        session_id: str,
        **changes: Any,
    ) -> dict[str, Any] | None:
        try:
            response = requests.patch(
                f"{self.base_url}/api/sessions/{session_id}",
                json=changes,
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return None

    def parse_voice_command(self, text: str) -> dict[str, Any] | None:
        try:
            response = requests.post(
                f"{self.base_url}/api/voice/command",
                json={"text": text},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return None

    def listen_voice(self) -> dict[str, Any] | None:
        try:
            response = requests.post(
                f"{self.base_url}/api/voice/listen",
                timeout=8.0,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return None

    def update_display(self, mode: str) -> dict[str, Any] | None:
        try:
            response = requests.patch(
                f"{self.base_url}/api/display",
                json={"mode": mode},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return None

    def process_live_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        garment_id: str,
        session_id: str | None,
        clothing_type: str,
        warping_method: str = "tps",
        blend_mode: str = "feathered",
        segmentation_method: str = "mediapipe",
        fit_scale_multiplier: float = 1.0,
        vertical_offset_ratio: float = 0.0,
        enable_lighting_match: bool = True,
        enable_body_shading: bool = True,
        mirror_flip: bool = True,
    ) -> dict[str, Any] | None:
        frame_rgb = frame_bgr[:, :, ::-1]
        with io.BytesIO() as buffer:
            Image.fromarray(frame_rgb).save(buffer, format="JPEG", quality=88)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        try:
            response = requests.post(
                f"{self.base_url}/api/tryon/live",
                json={
                    "person_image": encoded,
                    "garment_id": garment_id,
                    "session_id": session_id,
                    "clothing_type": clothing_type,
                    "warping_method": warping_method,
                    "blend_mode": blend_mode,
                    "segmentation_method": segmentation_method,
                    "fit_scale_multiplier": fit_scale_multiplier,
                    "vertical_offset_ratio": vertical_offset_ratio,
                    "enable_lighting_match": enable_lighting_match,
                    "enable_body_shading": enable_body_shading,
                    "mirror_flip": mirror_flip,
                },
                timeout=max(self.timeout, 3.0),
            )
            if response.status_code == 429:
                return {"busy": True}
            response.raise_for_status()
            result = response.json()
            output = result.get("output_image")
            if isinstance(output, str):
                try:
                    raw = base64.b64decode(output, validate=True)
                    with Image.open(io.BytesIO(raw)) as image:
                        result["output_rgb"] = np.asarray(image.convert("RGB"), dtype=np.uint8)
                except (binascii.Error, UnidentifiedImageError, OSError, ValueError):
                    return None
            return result
        except requests.Timeout:
            return {"busy": True}
        except requests.RequestException:
            return None
