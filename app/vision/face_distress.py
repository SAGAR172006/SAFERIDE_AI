"""Per-person facial distress (EmotiEffLib ONNX + 68-kpt geometry) and face-occlusion detector."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from app.core.types import FaceDistressSnapshot, PersonTrack
from app.vision.preprocessing import FrameQualityReport

logger = logging.getLogger(__name__)

_AFFECTNET_CLASSES = (
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
)


class FaceDistressAnalyzer:
    """
    Strictly person-bound facial expression & occlusion analyzer.
    Never runs global face detection on the full frame; operates only on
    TRACK_i's anatomically verified 68 face keypoints (RTMW indices 23..90).
    """

    def __init__(
        self,
        enabled: bool = True,
        face_covered_duration_sec: float = 2.0,
        load_onnx_model: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.face_covered_duration_sec = max(0.5, float(face_covered_duration_sec))
        self._fer = None
        self._init_error: Optional[str] = None
        self._covered_since: Dict[str, float] = {}

        if self.enabled and load_onnx_model:
            self._initialize()

    def _initialize(self) -> None:
        try:
            from emotiefflib.facial_analysis import EmotiEffLibRecognizer

            self._fer = EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_best_vgaf")
        except Exception as exc:
            self._init_error = f"EmotiEffLib init failed: {exc}"
            logger.warning(self._init_error)
            self._fer = None

    def prune_stale(self, active_track_ids: set[str]) -> None:
        for tid in list(self._covered_since.keys()):
            if tid not in active_track_ids:
                self._covered_since.pop(tid, None)

    @staticmethod
    def _extract_face_roi(
        frame_bgr: np.ndarray,
        face_xy: np.ndarray,
        face_scores: np.ndarray,
        pad_ratio: float = 0.22,
    ) -> Optional[np.ndarray]:
        valid = face_scores > 0.15
        if int(np.sum(valid)) < 8:
            return None
        pts = face_xy[valid]
        h, w = frame_bgr.shape[:2]
        x1 = float(np.min(pts[:, 0]))
        y1 = float(np.min(pts[:, 1]))
        x2 = float(np.max(pts[:, 0]))
        y2 = float(np.max(pts[:, 1]))
        bw = max(1e-4, x2 - x1)
        bh = max(1e-4, y2 - y1)
        px1 = max(0, int((x1 - pad_ratio * bw) * w))
        py1 = max(0, int((y1 - pad_ratio * bh) * h))
        px2 = min(w, int((x2 + pad_ratio * bw) * w))
        py2 = min(h, int((y2 + pad_ratio * bh) * h))
        if px2 - px1 < 16 or py2 - py1 < 16:
            return None
        return frame_bgr[py1:py2, px1:px2]

    @staticmethod
    def _geometric_tension(face_xy: np.ndarray, face_scores: np.ndarray) -> float:
        """
        Compute normalized geometric tension from COCO-WholeBody 68 face landmarks
        (local indices 0..67 corresponding to global 23..90):
          - inner brows: 21 (L inner), 22 (R inner) relative to eyes 39, 42
          - mouth openness / width: outer lips 48, 54, inner 62, 66
        """
        if face_xy.shape[0] < 68:
            return 0.0
        face_h = max(1e-4, float(np.max(face_xy[:, 1]) - np.min(face_xy[:, 1])))
        face_w = max(1e-4, float(np.max(face_xy[:, 0]) - np.min(face_xy[:, 0])))

        brow_cue = 0.0
        if np.all(face_scores[[21, 22, 39, 42]] > 0.2):
            l_dist = abs(float(face_xy[39, 1] - face_xy[21, 1])) / face_h
            r_dist = abs(float(face_xy[42, 1] - face_xy[22, 1])) / face_h
            # Elevated inner brow typically > 0.16 * face_h
            brow_cue = float(np.clip(((l_dist + r_dist) * 0.5 - 0.12) / 0.14, 0.0, 1.0))

        mouth_cue = 0.0
        if np.all(face_scores[[48, 54, 62, 66]] > 0.2):
            mouth_w = float(np.hypot(face_xy[54, 0] - face_xy[48, 0], face_xy[54, 1] - face_xy[48, 1])) / face_w
            mouth_open = abs(float(face_xy[66, 1] - face_xy[62, 1])) / face_h
            # Wide tense mouth or wide-open scream/gasp
            open_norm = float(np.clip((mouth_open - 0.04) / 0.16, 0.0, 1.0))
            stretch_norm = float(np.clip((mouth_w - 0.36) / 0.20, 0.0, 1.0))
            mouth_cue = max(open_norm, 0.7 * stretch_norm)

        return float(np.clip(0.5 * brow_cue + 0.5 * mouth_cue, 0.0, 1.0))

    @staticmethod
    def _head_roi_in_frame(kpts17: np.ndarray, sc17: np.ndarray) -> bool:
        if sc17[5] <= 0.60 or sc17[6] <= 0.60:
            return False
        mid = 0.5 * (kpts17[5] + kpts17[6])
        sw = float(np.hypot(kpts17[5, 0] - kpts17[6, 0], kpts17[5, 1] - kpts17[6, 1]))
        if sw < 0.03:
            return False
        head_top_y = float(mid[1]) - 0.85 * sw
        head_left_x = float(mid[0]) - 0.45 * sw
        head_right_x = float(mid[0]) + 0.45 * sw
        return head_top_y >= 0.02 and head_left_x >= 0.02 and head_right_x <= 0.98

    def analyze_track(
        self,
        frame_bgr: np.ndarray,
        track: PersonTrack,
        quality: FrameQualityReport,
        timestamp: float,
    ) -> FaceDistressSnapshot:
        snap = FaceDistressSnapshot(track_id=track.track_id)
        if not self.enabled or track.pose is None:
            self._covered_since.pop(track.track_id, None)
            return snap

        pose = track.pose
        snap.face_binding_status = pose.face_binding_status
        wb_xy = pose.wholebody_xy
        wb_sc = pose.wholebody_scores
        if wb_xy is None or wb_sc is None or wb_xy.shape[0] < 133:
            self._covered_since.pop(track.track_id, None)
            return snap

        face_xy = wb_xy[23:91]
        face_sc = wb_sc[23:91]
        face_conf = float(np.mean(face_sc))
        snap.face_keypoint_conf = round(face_conf, 3)

        # 1. Facial Emotion & Distress Score (only if face is anatomically verified)
        if pose.face_binding_status == "verified" and face_conf >= 0.25:
            self._covered_since.pop(track.track_id, None)
            geom_tension = self._geometric_tension(face_xy, face_sc)
            probs: Dict[str, float] = {}
            emo_distress = 0.0
            dom_emo = "Neutral"

            if self._fer is not None:
                roi = self._extract_face_roi(frame_bgr, face_xy, face_sc)
                if roi is not None:
                    try:
                        rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                        pred_emo, scores = self._fer.predict_emotions(rgb_roi, logits=False)
                        if len(scores) > 0:
                            arr = np.asarray(scores[0], dtype=np.float32)
                            # Softmax if needed
                            if np.min(arr) < 0.0 or abs(float(np.sum(arr)) - 1.0) > 0.05:
                                e = np.exp(arr - np.max(arr))
                                arr = e / max(1e-6, float(np.sum(e)))
                            for idx, cls_name in enumerate(_AFFECTNET_CLASSES):
                                if idx < len(arr):
                                    probs[cls_name] = round(float(arr[idx]), 4)
                            dom_emo = str(pred_emo[0]) if len(pred_emo) else _AFFECTNET_CLASSES[int(np.argmax(arr))]
                            emo_distress = (
                                1.00 * probs.get("Fear", 0.0)
                                + 0.65 * probs.get("Sadness", 0.0)
                                + 0.55 * probs.get("Anger", 0.0)
                                + 0.45 * probs.get("Surprise", 0.0)
                            )
                    except Exception as exc:
                        logger.debug("EmotiEffLib inference error on %s: %s", track.track_id, exc)

            vis_scale = float(np.clip((face_conf - 0.15) / 0.65, 0.25, 1.0))
            raw_distress = 0.72 * emo_distress + 0.28 * geom_tension if probs else geom_tension * 0.65
            snap.dominant_emotion = dom_emo
            snap.emotion_probs = probs
            snap.distress_score = round(float(np.clip(raw_distress * vis_scale * quality.quality_factor, 0.0, 1.0)), 3)
            return snap

        # 2. Face Covered / Tied Detector (>= 2.0s continuous)
        k17 = pose.keypoints_xy
        sc17 = pose.keypoint_scores
        shoulders_ok = bool(sc17[5] > 0.60 and sc17[6] > 0.60)
        head_in_frame = self._head_roi_in_frame(k17, sc17)
        quality_ok = bool(quality.blur_laplacian_var >= 35.0 and quality.mean_luma >= 12.0)

        # Sub-clusters (nose 27..35 -> local 27..35, mouth 48..67, eyes 36..47)
        nose_mouth_eye_ok = (
            float(np.mean(face_sc[27:36])) >= 0.25
            and float(np.mean(face_sc[36:48])) >= 0.25
            and float(np.mean(face_sc[48:68])) >= 0.25
        )

        if shoulders_ok and head_in_frame and quality_ok and (face_conf < 0.25 or not nose_mouth_eye_ok):
            since = self._covered_since.setdefault(track.track_id, timestamp)
            dur = max(0.0, timestamp - since)
            snap.face_covered_duration_sec = round(dur, 2)

            # Back-of-head guard: ears (3, 4) symmetrically visible while nose (0) & eyes (1, 2) absent
            ears_visible = bool(sc17[3] >= 0.40 and sc17[4] >= 0.40)
            front_absent = bool(sc17[0] < 0.25 and sc17[1] < 0.25 and sc17[2] < 0.25)
            reason = "possible_back_turned" if (ears_visible and front_absent) else "full_face_occluded"
            snap.face_covered_reason = reason

            if dur >= self.face_covered_duration_sec:
                snap.face_covered_candidate = True
        else:
            self._covered_since.pop(track.track_id, None)

        return snap
