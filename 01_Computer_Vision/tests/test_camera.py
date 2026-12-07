"""Unit and offline integration tests for camera capture, mirror flip, and RGB conversion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

CV_DIR = Path(__file__).resolve().parents[1]
if str(CV_DIR) not in sys.path:
    sys.path.insert(0, str(CV_DIR))

from camera_manager import CameraManager
from frame_processor import bgr_to_rgb, flip_frame_horizontally
from vision_config import VisionConfig


class _FakeCapture:
    """Simulated cv2.VideoCapture returning controlled sequences including dropped frames."""

    def __init__(self, frames_sequence):
        self._seq = list(frames_sequence)
        self._pos = 0
        self.released = False

    def isOpened(self):
        return not self.released

    def read(self):
        if self._pos >= len(self._seq):
            return False, None
        item = self._seq[self._pos]
        self._pos += 1
        return item

    def release(self):
        self.released = True


class TestCameraManagerAndFrameOrientation(unittest.TestCase):
    def test_default_laptop_camera_config(self):
        cfg = VisionConfig().validate()
        self.assertEqual(cfg.camera_index, 0)
        self.assertEqual((cfg.frame_width, cfg.frame_height), (1280, 720))
        self.assertEqual(cfg.target_fps, 30)
        self.assertTrue(cfg.mirror_flip)
        self.assertTrue(cfg.convert_to_rgb)

    def test_missing_video_raises_file_not_found(self):
        cfg = VisionConfig(video_path="nonexistent_demo_clip_12345.mp4")
        mgr = CameraManager(config=cfg)
        with self.assertRaises(FileNotFoundError):
            mgr.open()

    def test_safe_read_disconnect_handling_and_release(self):
        cfg = VisionConfig(max_consecutive_read_failures=2)
        sample = np.zeros((10, 20, 3), dtype=np.uint8)
        fake = _FakeCapture(
            [
                (True, sample),
                (False, None),  # 1 transient failure (< 2)
                (True, sample),  # recovers & resets failure counter
                (False, None),
                (False, None),  # 2 consecutive failures -> abort threshold reached
            ]
        )
        with CameraManager(config=cfg, capture=fake) as cam:
            ok1, f1 = cam.read_frame()
            self.assertTrue(ok1)
            self.assertIsNotNone(f1)
            self.assertFalse(cam.should_abort_on_failures())

            ok2, _ = cam.read_frame()
            self.assertFalse(ok2)
            self.assertFalse(cam.should_abort_on_failures())

            ok3, _ = cam.read_frame()
            self.assertTrue(ok3)
            self.assertFalse(cam.should_abort_on_failures())

            cam.read_frame()
            cam.read_frame()
            self.assertTrue(cam.should_abort_on_failures())

        self.assertTrue(fake.released)

    def test_mirror_flip_and_bgr_to_rgb(self):
        # BGR pixel at top-left: B=10, G=20, R=30; right half zero
        bgr = np.zeros((4, 6, 3), dtype=np.uint8)
        bgr[:, :3] = [10, 20, 30]
        bgr[:, 3:] = [40, 50, 60]

        flipped = flip_frame_horizontally(bgr)
        self.assertEqual(flipped[:, :3].tolist(), bgr[:, 3:][:, ::-1].tolist())
        self.assertEqual(flipped[:, 3:].tolist(), bgr[:, :3][:, ::-1].tolist())

        rgb = bgr_to_rgb(flipped)
        # Pixel in left half should now have [R, G, B] = [60, 50, 40]
        self.assertEqual(rgb[0, 0].tolist(), [60, 50, 40])
        self.assertEqual(rgb[0, 5].tolist(), [30, 20, 10])


if __name__ == "__main__":
    unittest.main()
