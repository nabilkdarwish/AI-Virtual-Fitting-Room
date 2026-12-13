"""Mirror visualization helper highlighting shoulders, chest, waist, hips, and tracking HUD."""

from __future__ import annotations

import numpy as np

try:
    from .frame_processor import FrameResult
    from .pose_estimation import CORE_TORSO_LANDMARKS, POSE_CONNECTIONS
except ImportError:
    from frame_processor import FrameResult
    from pose_estimation import CORE_TORSO_LANDMARKS, POSE_CONNECTIONS


class MirrorOverlayRenderer:
    """Draws body landmarks, chest/waist/torso anchors, bounding box, and live HUD onto BGR frames."""

    def __init__(
        self,
        show_landmarks: bool = True,
        show_skeleton: bool = True,
        show_bbox: bool = False,
        show_hud: bool = True,
    ) -> None:
        self.show_landmarks = bool(show_landmarks)
        self.show_skeleton = bool(show_skeleton)
        self.show_bbox = bool(show_bbox)
        self.show_hud = bool(show_hud)
        self._cv2 = None

    def _get_cv2(self):
        if self._cv2 is None:
            import cv2

            self._cv2 = cv2
        return self._cv2

    def render(
        self,
        bgr_frame: np.ndarray,
        result: FrameResult,
        smoother_label: str = "ma",
    ) -> np.ndarray:
        canvas = bgr_frame.copy()
        try:
            cv2 = self._get_cv2()
        except ImportError:
            return canvas

        if self.show_bbox and result.human_detection and result.human_detection.bbox_px is not None:
            x1, y1, x2, y2 = result.human_detection.bbox_px
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (100, 220, 255), 2)

        if self.show_landmarks and result.person_detected and result.landmarks:
            self._draw_pose(cv2, canvas, result, show_skeleton=self.show_skeleton)

        if self.show_hud:
            self._draw_hud(cv2, canvas, result, smoother_label)

        return canvas

    @staticmethod
    def _draw_pose(cv2, canvas: np.ndarray, result: FrameResult, show_skeleton: bool = True) -> None:
        lms = result.landmarks

        if show_skeleton:
            for a_name, b_name in POSE_CONNECTIONS:
                a = lms.get(a_name)
                b = lms.get(b_name)
                if a is None or b is None or not (a.visible and b.visible):
                    continue
                is_torso_edge = a_name in CORE_TORSO_LANDMARKS and b_name in CORE_TORSO_LANDMARKS
                color = (0, 215, 255) if is_torso_edge else (80, 220, 120)
                thickness = 3 if is_torso_edge else 2
                cv2.line(canvas, (a.pixel_x, a.pixel_y), (b.pixel_x, b.pixel_y), color, thickness, cv2.LINE_AA)

        if result.torso_metrics is not None:
            sc = result.torso_metrics.shoulder_center_px
            cc = result.torso_metrics.chest_center_px
            wc = result.torso_metrics.waist_center_px
            hc = result.torso_metrics.hip_center_px
            cv2.line(canvas, sc, hc, (255, 190, 0), 2, cv2.LINE_AA)
            for tag, pt_px, col in (("CHEST", cc, (255, 140, 0)), ("WAIST", wc, (255, 105, 180))):
                cv2.circle(canvas, pt_px, 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt_px, 4, col, -1, cv2.LINE_AA)
                cv2.putText(canvas, tag, (pt_px[0] + 8, pt_px[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        short_labels = {
            "left_shoulder": "L_SH",
            "right_shoulder": "R_SH",
            "left_hip": "L_HIP",
            "right_hip": "R_HIP",
        }
        for name, pt in lms.items():
            if not pt.visible:
                continue
            is_torso = name in CORE_TORSO_LANDMARKS
            radius = 7 if is_torso else 4
            fill = (0, 165, 255) if is_torso else (255, 255, 255)
            ring = (255, 255, 255) if is_torso else (40, 180, 99)
            cv2.circle(canvas, (pt.pixel_x, pt.pixel_y), radius + 2, ring, -1, cv2.LINE_AA)
            cv2.circle(canvas, (pt.pixel_x, pt.pixel_y), radius, fill, -1, cv2.LINE_AA)
            if name in short_labels:
                label = f"{short_labels[name]} ({pt.pixel_x},{pt.pixel_y})"
                cv2.putText(
                    canvas,
                    label,
                    (pt.pixel_x + 10, max(18, pt.pixel_y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (0, 230, 255),
                    1,
                    cv2.LINE_AA,
                )

    @staticmethod
    def _draw_hud(cv2, canvas: np.ndarray, result: FrameResult, smoother_label: str) -> None:
        h, w = canvas.shape[:2]
        panel_w = min(w - 20, 490)
        panel_h = 98 if result.torso_metrics is not None else 76

        overlay = canvas.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 22, 28), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

        if result.person_detected:
            track_id = result.tracking.track_id if result.tracking else 1
            status_text = f"PERSON DETECTED (#{track_id}) | Conf: {result.overall_confidence:.2f}"
            status_color = (80, 235, 130)
        else:
            status_text = f"NO PERSON DETECTED | Conf: {result.overall_confidence:.2f}"
            status_color = (80, 120, 255)

        cv2.putText(canvas, status_text, (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_color, 2, cv2.LINE_AA)

        vis_n = len([p for p in result.landmarks.values() if p.visible])
        meta = (
            f"FPS: {result.fps:4.1f} | Mirror: {'ON' if result.mirrored else 'OFF'} | "
            f"Smooth: {smoother_label} | Pts: {vis_n}/33"
        )
        cv2.putText(canvas, meta, (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (225, 228, 235), 1, cv2.LINE_AA)

        if result.torso_metrics is not None:
            tm = result.torso_metrics
            torso_txt = (
                f"Shoulder W: {tm.shoulder_width_px:.0f}px ({tm.shoulder_width_norm:.2f}) | "
                f"Torso H: {tm.torso_height_px:.0f}px | Tilt: {tm.shoulder_tilt_deg:+.1f} deg"
            )
            cv2.putText(canvas, torso_txt, (22, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

        controls = "Keys: [Q/ESC] Quit  [L] Landmarks  [M] Mirror  [S] Snapshot"
        cv2.putText(canvas, controls, (22, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1, cv2.LINE_AA)
