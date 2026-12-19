"""Real-time camera viewport with person tracks (Observed/Predicted), pose skeleton, and 21-hand landmarks."""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy

from app.core.types import (
    GestureClassification,
    HandGestureStateSnapshot,
    PersonTrack,
    TrackedHand,
    TrackVisibilityState,
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

POSE_CONNECTIONS = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def _draw_dashed_rect(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dash = 10
    for sx, sy, ex, ey in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        dist = int(np.hypot(ex - sx, ey - sy))
        if dist == 0:
            continue
        steps = max(1, dist // (dash * 2))
        for k in range(steps):
            t0 = (k * 2 * dash) / dist
            t1 = min(1.0, ((k * 2 + 1) * dash) / dist)
            a = (int(sx + (ex - sx) * t0), int(sy + (ey - sy) * t0))
            b = (int(sx + (ex - sx) * t1), int(sy + (ey - sy) * t1))
            cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


class VideoFeedWidget(QLabel):
    """Aspect-preserving video renderer for OpenCV BGR frames."""

    def __init__(self, placeholder_text: str = "Camera monitoring stopped.") -> None:
        super().__init__(placeholder_text)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(480, 320)
        self.setStyleSheet(
            "background-color: #101112; border: 1px solid #343638; border-radius: 6px; "
            "color: #707478; font-size: 13px; font-weight: 500;"
        )
        self._last_pixmap: QPixmap | None = None

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        tracked_hands: List[TrackedHand],
        hand_states: List[HandGestureStateSnapshot],
        show_landmarks: bool = True,
        person_tracks: Optional[List[PersonTrack]] = None,
        show_person_boxes: bool = True,
        show_pose_skeleton: bool = True,
        overlay_banner: str | None = None,
    ) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return

        need_draw = bool(
            overlay_banner
            or (show_landmarks and tracked_hands)
            or (person_tracks and (show_person_boxes or show_pose_skeleton))
        )
        canvas = frame_bgr.copy() if need_draw else frame_bgr
        h, w = canvas.shape[:2]

        # 1. Person bounding boxes (Observed = solid, Predicted = dashed amber) & pose skeleton
        if person_tracks:
            for trk in person_tracks:
                if show_person_boxes:
                    x1, y1, x2, y2 = trk.bbox_xyxy
                    p1 = (max(0, int(x1 * w)), max(0, int(y1 * h)))
                    p2 = (min(w - 1, int(x2 * w)), min(h - 1, int(y2 * h)))
                    if trk.visibility_state == TrackVisibilityState.OBSERVED:
                        p_color = (121, 183, 53)  # #35B779 Success Green (BGR)
                        extra_tags = []
                        if trk.restraint and trk.restraint.hands_bound_candidate:
                            p_color = (82, 82, 224)
                            extra_tags.append("BOUND")
                        if trk.face_distress:
                            if trk.face_distress.face_covered_candidate:
                                p_color = (82, 82, 224)
                                extra_tags.append("FACE_COV")
                            elif trk.face_distress.distress_score >= 0.40:
                                extra_tags.append(f"D:{trk.face_distress.distress_score:.2f}")
                        if any(r.physical_intrusion or r.lockstep_dragging for r in trk.coercion_context):
                            p_color = (59, 168, 229)
                            extra_tags.append("COERCION")
                        cv2.rectangle(canvas, p1, p2, p_color, 2)
                        suffix = (" " + " ".join(extra_tags)) if extra_tags else ""
                        tag = f"{trk.track_id} [OBS {trk.confidence:.2f}]{suffix}"
                    else:
                        p_color = (59, 168, 229)  # #E5A83B Warning Amber (BGR)
                        _draw_dashed_rect(canvas, p1, p2, p_color, 2)
                        tag = f"{trk.track_id} [PRED {trk.confidence:.2f}]"

                    cv2.rectangle(canvas, (p1[0], max(0, p1[1] - 22)), (min(w - 1, p1[0] + 210), p1[1]), (22, 21, 20), -1)
                    cv2.putText(
                        canvas,
                        tag,
                        (p1[0] + 4, max(15, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        p_color,
                        1,
                        cv2.LINE_AA,
                    )

                if show_pose_skeleton and trk.pose is not None and trk.visibility_state == TrackVisibilityState.OBSERVED:
                    kxy = trk.pose.keypoints_xy
                    ksc = trk.pose.keypoint_scores
                    pts_px = [(int(kxy[i, 0] * w), int(kxy[i, 1] * h)) for i in range(min(17, len(kxy)))]
                    for a, b in POSE_CONNECTIONS:
                        if a < len(pts_px) and b < len(pts_px) and ksc[a] > 0.25 and ksc[b] > 0.25:
                            cv2.line(canvas, pts_px[a], pts_px[b], (161, 161, 161), 2, cv2.LINE_AA)
                    for i, (px, py) in enumerate(pts_px):
                        if ksc[i] > 0.25:
                            cv2.circle(canvas, (px, py), 3, (242, 242, 242), -1, cv2.LINE_AA)

        # 2. Hand landmarks & gesture tags
        state_by_id = {hs.hand_id: hs for hs in hand_states}
        if show_landmarks and tracked_hands:
            for th in tracked_hands:
                hs = state_by_id.get(th.hand_id)
                cls = hs.classification if hs else GestureClassification.NORMAL
                if cls == GestureClassification.EMERGENCY:
                    color = (82, 82, 224)    # #E05252 Emergency Red (BGR)
                elif cls in (GestureClassification.UNCONFIRMED, GestureClassification.EXPERIMENTAL_CUE):
                    color = (59, 168, 229)   # #E5A83B Warning Amber (BGR)
                else:
                    color = (242, 242, 242)  # #F2F2F2 Smoke White (BGR)

                xmin, ymin, xmax, ymax = th.detection.bbox_norm
                p1 = (max(0, int(xmin * w) - 10), max(0, int(ymin * h) - 10))
                p2 = (min(w - 1, int(xmax * w) + 10), min(h - 1, int(ymax * h) + 10))
                cv2.rectangle(canvas, p1, p2, color, 2)

                pts = th.detection.landmarks_norm
                px_pts = [(int(pts[i, 0] * w), int(pts[i, 1] * h)) for i in range(21)]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(canvas, px_pts[a], px_pts[b], color, 2, cv2.LINE_AA)
                for px, py in px_pts:
                    cv2.circle(canvas, (px, py), 3, (248, 250, 252), -1, cv2.LINE_AA)

                label = f"H{th.hand_id} ({th.detection.handedness[0]})"
                if hs:
                    if hs.stage_progress == 2:
                        label += " | STAGE 2 CLEARED — CLOSE FINGERS"
                    elif hs.stage_progress == 1:
                        label += " | STAGE 1/3 PALM"
                    else:
                        label += f" | {hs.gesture_name}"
                cv2.putText(
                    canvas,
                    label,
                    (p1[0], max(20, p1[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        # On-spot Stage 2 / Stage 3 HUD feedback directly on video feed
        max_stage = max((hs.stage_progress for hs in hand_states), default=0)
        if max_stage == 2:
            cv2.rectangle(canvas, (10, 50), (min(w - 10, 520), 84), (20, 21, 22), -1)
            cv2.rectangle(canvas, (10, 50), (min(w - 10, 520), 84), (59, 168, 229), 2)
            cv2.putText(
                canvas,
                "STAGE 2 CLEARED — CLOSE FINGERS OVER THUMB",
                (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (59, 168, 229),
                2,
                cv2.LINE_AA,
            )
        elif max_stage == 3:
            cv2.rectangle(canvas, (10, 50), (min(w - 10, 520), 84), (20, 21, 22), -1)
            cv2.rectangle(canvas, (10, 50), (min(w - 10, 520), 84), (82, 82, 224), 2)
            cv2.putText(
                canvas,
                "STAGE 3 CLEARED — SIGNAL FOR HELP CONFIRMED",
                (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (82, 82, 224),
                2,
                cv2.LINE_AA,
            )

        if overlay_banner:
            cv2.rectangle(canvas, (10, 10), (min(w - 10, 420), 42), (20, 21, 22), -1)
            cv2.rectangle(canvas, (10, 10), (min(w - 10, 420), 42), (52, 54, 56), 1)
            cv2.putText(
                canvas,
                overlay_banner,
                (20, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (242, 242, 242),
                1,
                cv2.LINE_AA,
            )

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def clear_feed(self, message: str = "Camera monitoring stopped.") -> None:
        self._last_pixmap = None
        self.clear()
        self.setText(message)
