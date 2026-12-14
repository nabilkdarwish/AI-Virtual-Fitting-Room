# 01_Computer_Vision

Human detection, webcam video acquisition, and real-time 33-point skeletal pose estimation (`MediaPipe PoseLandmarker`) for the Virtual Fitting Room pipeline.

## Responsibilities
1. Open the built-in laptop camera (`index=0`) cleanly at target resolution and frame rate (`camera_manager.py`).
2. Apply mirror horizontal flipping and BGR-to-RGB color conversion (`frame_processor.py`).
3. Verify person presence and bounding box framing (`human_detection.py`).
4. Extract 33 body landmarks focusing on shoulders, elbows, wrists, hips, knees, and ankles (`pose_estimation.py`).
5. Maintain cross-frame subject tracking (`body_tracking.py`) and smooth landmarks temporally via moving averages (`pose_smoothing.py`).
6. Deliver structured `FrameResult` handoff payloads (`frame`, `keypoints_dict`) to `02_Image_Processing` and `04_Virtual_TryOn`.

## Key Files
- `vision_config.py`: Camera resolution, confidence thresholds, and landmark model settings.
- `camera_manager.py`: Camera stream lifecycle and safe frame acquisition.
- `frame_processor.py`: End-to-end stage coordinator emitting `FrameResult`.
- `human_detection.py`: Person presence verification and bounding-box calculation.
- `pose_estimation.py`: MediaPipe `PoseLandmarker` / legacy pose wrapper.
- `body_tracking.py`: Multi-frame ID persistence and subject stability checks.
- `pose_smoothing.py`: Exponential moving average / window filter for landmark stability.
- `renderer.py`: Landmark skeleton and bounding-box visualization overlay helpers.

## Tests
```bash
pytest 01_Computer_Vision/tests -v
```
