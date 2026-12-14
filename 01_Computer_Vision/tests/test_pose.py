"""Unit and integration tests for 33-point pose estimation, smoothing, tracking, and handoff output."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CV_DIR = Path(__file__).resolve().parents[1]
if str(CV_DIR) not in sys.path:
    sys.path.insert(0, str(CV_DIR))

from body_tracking import BodyTracker
from camera_manager import CameraManager

try:
    from exporter import JsonSessionExporter
except ImportError:
    JsonSessionExporter = None
from frame_processor import FrameProcessor
from pose_estimation import (
    MEDIAPIPE_33_LANDMARKS,
    BasePoseDetector,
    LandmarkPoint,
    PoseDetectionOutput,
    PoseEstimator,
    RawLandmark,
    compute_derived_anchors,
    compute_torso_metrics,
    normalized_to_pixel,
)
from pose_smoothing import PoseSmoother
from renderer import MirrorOverlayRenderer
from vision_config import VisionConfig


class _MockPose33Detector(BasePoseDetector):
    """Deterministic mock emitting all 33 pose landmarks on bright frames, none on dark frames."""

    def __init__(self):
        self.closed = False

    def detect(self, rgb_frame: np.ndarray) -> PoseDetectionOutput:
        if float(rgb_frame.mean()) < 10.0:
            return PoseDetectionOutput(
                person_detected=False, overall_confidence=0.0, landmarks={}
            )

        lms = {}
        for idx, name in MEDIAPIPE_33_LANDMARKS.items():
            # deterministic body coordinates centered in torso
            x = 0.50
            y = 0.50
            if name == "left_shoulder":
                x, y = 0.40, 0.30
            elif name == "right_shoulder":
                x, y = 0.60, 0.30
            elif name == "left_hip":
                x, y = 0.42, 0.70
            elif name == "right_hip":
                x, y = 0.58, 0.70
            elif name == "left_elbow":
                x, y = 0.34, 0.48
            elif name == "right_elbow":
                x, y = 0.66, 0.48
            elif name == "left_wrist":
                x, y = 0.30, 0.65
            elif name == "right_wrist":
                x, y = 0.70, 0.65
            lms[name] = RawLandmark(idx, name, x, y, -0.05, 0.94)
        return PoseDetectionOutput(
            person_detected=True, overall_confidence=0.94, landmarks=lms
        )

    def close(self) -> None:
        self.closed = True


class _FakeSequenceCapture:
    def __init__(self, frames):
        self.frames = list(frames)
        self.idx = 0
        self.released = False

    def isOpened(self):
        return not self.released

    def read(self):
        if self.idx >= len(self.frames):
            return False, None
        f = self.frames[self.idx]
        self.idx += 1
        return True, f

    def release(self):
        self.released = True


class TestPoseAndTrackingPipeline(unittest.TestCase):
    def test_33_landmarks_and_torso_chest_waist_projection(self):
        self.assertEqual(len(MEDIAPIPE_33_LANDMARKS), 33)
        self.assertEqual(normalized_to_pixel(0.5, 0.5, 1281, 721), (640, 360))

        lms = {
            "left_shoulder": LandmarkPoint(
                "left_shoulder", 0.4, 0.2, 0.0, 400, 200, 0.95, True, True, 11
            ),
            "right_shoulder": LandmarkPoint(
                "right_shoulder", 0.6, 0.2, 0.0, 600, 200, 0.95, True, True, 12
            ),
            "left_hip": LandmarkPoint(
                "left_hip", 0.42, 0.6, 0.0, 420, 600, 0.92, True, True, 23
            ),
            "right_hip": LandmarkPoint(
                "right_hip", 0.58, 0.6, 0.0, 580, 600, 0.92, True, True, 24
            ),
        }
        torso = compute_torso_metrics(lms, 1001, 1001)
        self.assertIsNotNone(torso)
        self.assertEqual(torso.chest_center_px, (500, 320))
        self.assertEqual(torso.waist_center_px, (500, 528))
        self.assertAlmostEqual(torso.shoulder_width_px, 200.0, places=3)

    def test_moving_average_and_ema_smoothing_reduce_jitter(self):
        for method in ("moving_average", "ema"):
            smoother = PoseSmoother(method=method, window_size=5, ema_alpha=0.25)
            raw = [0.5 + (0.05 if i % 2 == 0 else -0.05) for i in range(30)]
            smoothed = []
            for i, x in enumerate(raw):
                out, applied = smoother.smooth(
                    {"left_shoulder": (x, 0.3, 0.0)}, timestamp_ms=i * 33.3
                )
                self.assertTrue(applied)
                smoothed.append(out["left_shoulder"][0])
            raw_var = sum(abs(raw[i] - raw[i - 1]) for i in range(1, len(raw)))
            smooth_var = sum(
                abs(smoothed[i] - smoothed[i - 1]) for i in range(1, len(smoothed))
            )
            self.assertLess(smooth_var, 0.45 * raw_var)

    def test_body_tracker_continuity_and_reset(self):
        tracker = BodyTracker(max_missing_frames=2)
        lms = {
            "left_shoulder": LandmarkPoint(
                "left_shoulder", 0.4, 0.3, 0.0, 400, 300, 0.9, True
            ),
            "right_shoulder": LandmarkPoint(
                "right_shoulder", 0.6, 0.3, 0.0, 600, 300, 0.9, True
            ),
            "left_hip": LandmarkPoint("left_hip", 0.4, 0.6, 0.0, 400, 600, 0.9, True),
            "right_hip": LandmarkPoint("right_hip", 0.6, 0.6, 0.0, 600, 600, 0.9, True),
        }
        s1 = tracker.update(True, lms)
        self.assertEqual((s1.track_id, s1.status), (1, "NEW_TRACK"))
        s2 = tracker.update(True, lms)
        self.assertEqual(
            (s2.track_id, s2.status, s2.frames_tracked), (1, "TRACKING", 2)
        )
        # brief 1-frame drop keeps same track_id and does NOT reset smoother
        s3 = tracker.update(False, {})
        self.assertEqual(
            (s3.status, s3.should_reset_smoother), ("LOST_TEMPORARILY", False)
        )
        s4 = tracker.update(True, lms)
        self.assertEqual((s4.track_id, s4.status), (1, "REACQUIRED"))
        # missing for > 2 frames resets track & signals smoother reset
        tracker.update(False, {})
        tracker.update(False, {})
        s_lost = tracker.update(False, {})
        self.assertEqual(
            (s_lost.status, s_lost.should_reset_smoother), ("LOST_RESET", True)
        )
        s_new = tracker.update(True, lms)
        self.assertEqual((s_new.track_id, s_new.status), (2, "NEW_TRACK"))

    def test_end_to_end_frame_processor_mirrored_rgb_and_keypoints_dict(self):
        cfg = VisionConfig(
            mirror_flip=True,
            convert_to_rgb=True,
            smoothing_method="moving_average",
            headless=True,
        )
        # distinct BGR colors on left vs right to prove mirror + RGB swap
        bright_bgr = np.zeros((100, 160, 3), dtype=np.uint8)
        bright_bgr[:, :80] = [
            10,
            20,
            200,
        ]  # blue=10, Green=20, Red=200 on original left
        bright_bgr[:, 80:] = [
            200,
            50,
            30,
        ]  # blue=200, Green=50, Red=30 on original right
        dark_bgr = np.zeros((100, 160, 3), dtype=np.uint8)

        det = _MockPose33Detector()
        cam = CameraManager(
            config=cfg, capture=_FakeSequenceCapture([bright_bgr, dark_bgr])
        )

        outputs = []
        with FrameProcessor(config=cfg, camera=cam, detector=det) as proc:
            for res in proc.iter_frames():
                outputs.append(res)

        self.assertTrue(det.closed)
        self.assertEqual(len(outputs), 2)

        r0 = outputs[0]
        frame_rgb, kp = r0.to_handoff_tuple()
        # mirrored RGB frame: original right [B=200, G=50, R=30] -> mirrored left in RGB=[30, 50, 200]
        self.assertEqual(frame_rgb[0, 0].tolist(), [30, 50, 200])
        self.assertTrue(kp["person_detected"])
        self.assertIn("chest", kp)
        self.assertIn("waist", kp)
        self.assertIn("left", kp["shoulders"])
        self.assertIn("left", kp["elbows"])
        self.assertIn("left", kp["wrists"])
        self.assertEqual(len(kp["landmarks_33"]), 33)

        # frame 1: user out of frame -> safe empty state & NO_PERSON_DETECTED
        r1 = outputs[1]
        self.assertFalse(r1.person_detected)
        self.assertEqual(
            r1.keypoints_dict["human_detection"]["status_code"], "NO_PERSON_DETECTED"
        )
        self.assertEqual(r1.keypoints_dict["landmarks_33"], {})

        # built-in JSON serialization check
        raw_json = json.loads(r0.to_json())
        self.assertTrue(raw_json["person_detected"])
        self.assertEqual(raw_json["color_space"], "RGB")
        self.assertIsInstance(r0.annotated_bgr_frame, np.ndarray)

        if JsonSessionExporter is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                out_json = Path(tmpdir) / "pose_log.json"
                exp = JsonSessionExporter(out_json, source_description="mock_camera")
                for item in outputs:
                    exp.write_frame(item)
                exp.close()
                saved = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(saved["summary"]["total_frames"], 2)
                self.assertEqual(saved["summary"]["detected_frames"], 1)

    def test_closeup_shot_estimates_chest_and_waist_when_hips_clipped(self):
        lms = {
            "left_shoulder": LandmarkPoint(
                "left_shoulder", 0.35, 0.45, 0.0, 448, 324, 0.94, True, True, 11
            ),
            "right_shoulder": LandmarkPoint(
                "right_shoulder", 0.65, 0.45, 0.0, 832, 324, 0.94, True, True, 12
            ),
            "left_hip": LandmarkPoint(
                "left_hip", 0.36, 1.0, 0.0, 460, 719, 0.0, False, False, 23
            ),
            "right_hip": LandmarkPoint(
                "right_hip", 0.64, 1.0, 0.0, 819, 719, 0.0, False, False, 24
            ),
        }
        torso = compute_torso_metrics(lms, 1280, 720)
        self.assertIsNotNone(torso)
        self.assertGreater(torso.chest_center_px[1], torso.shoulder_center_px[1])
        self.assertGreater(torso.waist_center_px[1], torso.chest_center_px[1])
        self.assertGreater(torso.torso_height_px, 400.0)

        anchors = compute_derived_anchors(lms, torso)
        self.assertIn("chest", anchors)
        self.assertIn("waist", anchors)
        self.assertAlmostEqual(anchors["chest"].confidence, 0.94, places=3)

    def test_renderer_loaded_by_frame_processor(self):
        cfg = VisionConfig(headless=True)
        with FrameProcessor(config=cfg, detector=_MockPose33Detector()) as proc:
            self.assertIsInstance(proc.renderer, MirrorOverlayRenderer)
            res = proc.process_frame(np.full((64, 64, 3), 180, dtype=np.uint8))
            self.assertIsNotNone(res.annotated_bgr_frame)
            self.assertEqual(res.annotated_bgr_frame.shape, (64, 64, 3))

    def test_pose_estimator_tasks_backend_without_mp_solutions(self):
        fake_lms = []
        for idx, name in MEDIAPIPE_33_LANDMARKS.items():
            x, y, vis = 0.5, 0.5, 0.92
            if name == "left_shoulder":
                x, y = 0.38, 0.35
            elif name == "right_shoulder":
                x, y = 0.62, 0.35
            elif name in ("left_hip", "right_hip"):
                x = 0.40 if name == "left_hip" else 0.60
                y = 1.02  # clipped below frame edge in close-up
            fake_lms.append(types.SimpleNamespace(x=x, y=y, z=-0.02, visibility=vis))

        created_instances = []

        class _FakeLandmarker:
            def __init__(self, options):
                self.options = options
                self.timestamps = []
                self.closed = False
                created_instances.append(self)

            def detect_for_video(self, image, timestamp_ms):
                self.timestamps.append(timestamp_ms)
                return types.SimpleNamespace(pose_landmarks=[fake_lms])

            def close(self):
                self.closed = True

        fake_mp = types.ModuleType("mediapipe")
        fake_mp.ImageFormat = types.SimpleNamespace(SRGB="SRGB")
        fake_mp.Image = lambda image_format, data: types.SimpleNamespace(
            image_format=image_format, data=data
        )
        fake_mp_tasks = types.ModuleType("mediapipe.tasks")
        fake_mp_tasks_python = types.ModuleType("mediapipe.tasks.python")
        fake_mp_tasks_python.BaseOptions = lambda **kw: types.SimpleNamespace(**kw)
        fake_mp_vision = types.ModuleType("mediapipe.tasks.python.vision")
        fake_mp_vision.RunningMode = types.SimpleNamespace(IMAGE="IMAGE", VIDEO="VIDEO")
        fake_mp_vision.PoseLandmarkerOptions = lambda **kw: types.SimpleNamespace(**kw)
        fake_mp_vision.PoseLandmarker = types.SimpleNamespace(
            create_from_options=lambda opts: _FakeLandmarker(opts)
        )
        fake_mp_tasks.python = fake_mp_tasks_python
        fake_mp_tasks_python.vision = fake_mp_vision
        fake_mp.tasks = fake_mp_tasks

        with tempfile.NamedTemporaryFile(suffix=".task", delete=False) as tmp:
            tmp.write(b"fake-tflite-bundle")
            task_path = Path(tmp.name)

        try:
            modules_patch = {
                "mediapipe": fake_mp,
                "mediapipe.tasks": fake_mp_tasks,
                "mediapipe.tasks.python": fake_mp_tasks_python,
                "mediapipe.tasks.python.vision": fake_mp_vision,
            }
            with mock.patch.dict(sys.modules, modules_patch):
                cfg = VisionConfig(pose_model_path=str(task_path))
                est = PoseEstimator(cfg)
                self.assertEqual(est._backend, "tasks")
                out1 = est.detect(np.zeros((120, 160, 3), dtype=np.uint8))
                out2 = est.detect(np.zeros((120, 160, 3), dtype=np.uint8))
                self.assertTrue(out1.person_detected)
                self.assertEqual(out1.landmarks["left_hip"].confidence, 0.0)
                self.assertGreater(out1.landmarks["left_shoulder"].confidence, 0.9)
                self.assertGreater(
                    created_instances[0].timestamps[1],
                    created_instances[0].timestamps[0],
                )
                est.reset_video_state()
                self.assertTrue(created_instances[0].closed)
                self.assertEqual(len(created_instances), 2)
                est.close()
                self.assertTrue(created_instances[1].closed)
                with self.assertRaises(RuntimeError):
                    est.detect(np.zeros((120, 160, 3), dtype=np.uint8))
        finally:
            task_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
