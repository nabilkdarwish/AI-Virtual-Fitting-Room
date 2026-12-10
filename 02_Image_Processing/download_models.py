"""Download pretrained MediaPipe TFLite segmentation weights into Models/pretrained/."""

from __future__ import annotations

import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRETRAINED_DIR = PROJECT_ROOT / "Models" / "pretrained"

MODELS: dict[str, str] = {
    "selfie_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite"
    ),
    "selfie_multiclass_256x256.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_multiclass_256x256/float32/latest/"
        "selfie_multiclass_256x256.tflite"
    ),
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/latest/"
        "pose_landmarker_full.task"
    ),
}


def download_models(target_dir: Path = PRETRAINED_DIR, force: bool = False) -> None:
    """Download required MediaPipe TFLite models if missing."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        dest = target_dir / filename
        if dest.is_file() and dest.stat().st_size > 0 and not force:
            print(f"[OK] Already exists: {dest} ({dest.stat().st_size} bytes)")
            continue
        print(f"[Downloading] {filename} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"[Done] Saved to {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    download_models()
