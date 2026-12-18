"""Multi-person tracking with ByteTrack and BoT-SORT modes, temporary IDs, and occlusion states."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.core.types import PersonDetection, PersonTrack, TrackVisibilityState


class TrackerAlgorithm(str, Enum):
    BYTETRACK = "ByteTrack"
    BOTSORT = "BoT-SORT"


def _xyxy_to_cxcywh(b: Tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = b
    w = max(1e-4, x2 - x1)
    h = max(1e-4, y2 - y1)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, w, h], dtype=np.float32)


def _cxcywh_to_xyxy(s: np.ndarray) -> Tuple[float, float, float, float]:
    cx, cy, w, h = float(s[0]), float(s[1]), max(1e-4, float(s[2])), max(1e-4, float(s[3]))
    x1 = float(np.clip(cx - 0.5 * w, 0.0, 1.0))
    y1 = float(np.clip(cy - 0.5 * h, 0.0, 1.0))
    x2 = float(np.clip(cx + 0.5 * w, 0.0, 1.0))
    y2 = float(np.clip(cy + 0.5 * h, 0.0, 1.0))
    return (x1, y1, x2, y2)


def _iou_matrix(boxes_a: List[Tuple[float, float, float, float]], boxes_b: List[Tuple[float, float, float, float]]) -> np.ndarray:
    m, n = len(boxes_a), len(boxes_b)
    mat = np.zeros((m, n), dtype=np.float32)
    for i, (ax1, ay1, ax2, ay2) in enumerate(boxes_a):
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        for j, (bx1, by1, bx2, by2) in enumerate(boxes_b):
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter > 0.0:
                area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
                mat[i, j] = inter / (area_a + area_b - inter)
    return mat


def _extract_torso_hsv_hist(frame_bgr: Optional[np.ndarray], bbox: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int((bbox[0] + 0.15 * (bbox[2] - bbox[0])) * w))
    x2 = min(w, int((bbox[2] - 0.15 * (bbox[2] - bbox[0])) * w))
    y1 = max(0, int((bbox[1] + 0.15 * (bbox[3] - bbox[1])) * h))
    y2 = min(h, int((bbox[1] + 0.65 * (bbox[3] - bbox[1])) * h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    return (hist / norm) if norm > 1e-6 else None


class _KalmanBoxTracker:
    """8-state constant-velocity Kalman tracker [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox_xyxy: Tuple[float, float, float, float]) -> None:
        self.x = np.zeros(8, dtype=np.float32)
        self.x[:4] = _xyxy_to_cxcywh(bbox_xyxy)
        self.P = np.eye(8, dtype=np.float32) * 0.05
        self.P[4:, 4:] *= 0.2

    def predict(self, dt: float) -> Tuple[float, float, float, float]:
        dt = float(np.clip(dt, 0.005, 0.5))
        F = np.eye(8, dtype=np.float32)
        for i in range(4):
            F[i, i + 4] = dt
        Q = np.eye(8, dtype=np.float32) * (0.015 * dt)
        Q[4:, 4:] *= 2.0
        self.x = F @ self.x
        # Clamp velocities and box dimensions
        self.x[2] = max(0.02, self.x[2])
        self.x[3] = max(0.04, self.x[3])
        self.P = F @ self.P @ F.T + Q
        return _cxcywh_to_xyxy(self.x[:4])

    def update(self, bbox_xyxy: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        z = _xyxy_to_cxcywh(bbox_xyxy)
        H = np.zeros((4, 8), dtype=np.float32)
        H[:4, :4] = np.eye(4, dtype=np.float32)
        R = np.eye(4, dtype=np.float32) * 0.01
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8, dtype=np.float32) - K @ H) @ self.P
        return _cxcywh_to_xyxy(self.x[:4])


@dataclass
class _PersonTrackState:
    numeric_id: int
    track_id: str
    camera_id: str
    kalman: _KalmanBoxTracker
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    base_confidence: float
    visibility_state: TrackVisibilityState
    last_observed_ts: float
    last_update_ts: float
    frames_occluded: int = 0
    hits: int = 1
    appearance_hist: Optional[np.ndarray] = None
    history: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: collections.deque(maxlen=90)
    )


class MultiPersonTracker:
    """
    Temporary-ID multi-person tracker supporting ByteTrack and BoT-SORT association.
    Enforces max_people_per_camera (default 5) and strict Observed/Predicted/Lost semantics.
    """

    def __init__(
        self,
        camera_id: str = "CAM_01",
        algorithm: TrackerAlgorithm = TrackerAlgorithm.BYTETRACK,
        max_people: int = 5,
        high_conf_thresh: float = 0.45,
        low_conf_thresh: float = 0.15,
        iou_match_thresh: float = 0.25,
        max_occlusion_sec: float = 1.2,
        confidence_decay_rate: float = 1.2,
    ) -> None:
        self.camera_id = camera_id
        self.algorithm = algorithm
        self.max_people = max(1, int(max_people))
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.iou_match_thresh = iou_match_thresh
        self.max_occlusion_sec = max_occlusion_sec
        self.confidence_decay_rate = confidence_decay_rate

        self._next_id = 1
        self._tracks: Dict[int, _PersonTrackState] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def set_algorithm(self, algorithm: TrackerAlgorithm) -> None:
        self.algorithm = algorithm

    def _associate(
        self,
        track_ids: List[int],
        dets: List[PersonDetection],
        det_hists: List[Optional[np.ndarray]],
        iou_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_ids or not dets:
            return [], list(track_ids), list(range(len(dets)))

        trk_boxes = [self._tracks[tid].bbox_xyxy for tid in track_ids]
        det_boxes = [d.bbox_xyxy for d in dets]
        ious = _iou_matrix(trk_boxes, det_boxes)

        cost = 1.0 - ious
        if self.algorithm == TrackerAlgorithm.BOTSORT:
            # Fuse torso appearance cosine distance + center proximity for crossing/occlusion
            for i, tid in enumerate(track_ids):
                thist = self._tracks[tid].appearance_hist
                tcx, tcy = (
                    0.5 * (trk_boxes[i][0] + trk_boxes[i][2]),
                    0.5 * (trk_boxes[i][1] + trk_boxes[i][3]),
                )
                for j, dbox in enumerate(det_boxes):
                    dcx, dcy = 0.5 * (dbox[0] + dbox[2]), 0.5 * (dbox[1] + dbox[3])
                    cdist = min(1.0, math.hypot(dcx - tcx, dcy - tcy) / 0.35)
                    app_dist = 0.5
                    if thist is not None and det_hists[j] is not None:
                        sim = float(np.clip(np.dot(thist, det_hists[j]), 0.0, 1.0))
                        app_dist = 1.0 - sim
                    cost[i, j] = 0.60 * (1.0 - ious[i, j]) + 0.25 * app_dist + 0.15 * cdist

        row_ind, col_ind = linear_sum_assignment(cost)
        matches: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        max_cost = 1.0 - iou_thresh + (0.18 if self.algorithm == TrackerAlgorithm.BOTSORT else 0.0)
        for r, c in zip(row_ind, col_ind):
            if ious[r, c] >= iou_thresh or (
                self.algorithm == TrackerAlgorithm.BOTSORT and cost[r, c] <= max_cost and ious[r, c] >= 0.08
            ):
                matches.append((track_ids[r], c))
                matched_t.add(track_ids[r])
                matched_d.add(c)

        unmatched_t = [tid for tid in track_ids if tid not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(
        self,
        detections: List[PersonDetection],
        timestamp: float,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> Tuple[List[PersonTrack], List[PersonTrack]]:
        """
        Update tracker with current frame detections.
        Returns: (active_tracks, lost_tracks_this_step)
        """
        # 1. Predict step for existing tracks
        for trk in self._tracks.values():
            dt = timestamp - trk.last_update_ts
            trk.bbox_xyxy = trk.kalman.predict(dt)
            trk.last_update_ts = timestamp

        # Split detections into high-conf & low-conf (ByteTrack two-stage)
        high_dets = [d for d in detections if d.confidence >= self.high_conf_thresh]
        low_dets = [d for d in detections if self.low_conf_thresh <= d.confidence < self.high_conf_thresh]

        need_hist = self.algorithm == TrackerAlgorithm.BOTSORT and frame_bgr is not None
        high_hists = [_extract_torso_hsv_hist(frame_bgr, d.bbox_xyxy) if need_hist else None for d in high_dets]
        low_hists = [_extract_torso_hsv_hist(frame_bgr, d.bbox_xyxy) if need_hist else None for d in low_dets]

        all_track_ids = list(self._tracks.keys())
        matches_1, unmatched_t1, unmatched_high_d = self._associate(
            all_track_ids, high_dets, high_hists, self.iou_match_thresh
        )

        # Stage 2: Associate remaining tracks with low-confidence detections (occlusion recovery)
        matches_2, unmatched_t2, _ = self._associate(
            unmatched_t1, low_dets, low_hists, max(0.15, self.iou_match_thresh - 0.1)
        )

        def _apply_match(tid: int, det: PersonDetection, hist: Optional[np.ndarray]) -> None:
            trk = self._tracks[tid]
            trk.bbox_xyxy = trk.kalman.update(det.bbox_xyxy)
            trk.confidence = det.confidence
            trk.base_confidence = det.confidence
            trk.visibility_state = TrackVisibilityState.OBSERVED
            trk.last_observed_ts = timestamp
            trk.frames_occluded = 0
            trk.hits += 1
            cx = 0.5 * (trk.bbox_xyxy[0] + trk.bbox_xyxy[2])
            cy = 0.5 * (trk.bbox_xyxy[1] + trk.bbox_xyxy[3])
            trk.history.append((timestamp, cx, cy))
            if hist is not None:
                if trk.appearance_hist is None:
                    trk.appearance_hist = hist
                else:
                    blended = 0.8 * trk.appearance_hist + 0.2 * hist
                    n = float(np.linalg.norm(blended))
                    trk.appearance_hist = blended / n if n > 1e-6 else hist

        for tid, d_idx in matches_1:
            _apply_match(tid, high_dets[d_idx], high_hists[d_idx])
        for tid, d_idx in matches_2:
            _apply_match(tid, low_dets[d_idx], low_hists[d_idx])

        # Mark unmatched tracks as PREDICTED with decaying confidence, or LOST if expired
        lost_tracks: List[PersonTrack] = []
        for tid in unmatched_t2:
            trk = self._tracks[tid]
            occluded_sec = timestamp - trk.last_observed_ts
            if occluded_sec > self.max_occlusion_sec:
                cx = 0.5 * (trk.bbox_xyxy[0] + trk.bbox_xyxy[2])
                cy = 0.5 * (trk.bbox_xyxy[1] + trk.bbox_xyxy[3])
                lost_tracks.append(
                    PersonTrack(
                        track_id=trk.track_id,
                        numeric_id=trk.numeric_id,
                        camera_id=trk.camera_id,
                        bbox_xyxy=trk.bbox_xyxy,
                        center_xy=(cx, cy),
                        confidence=0.0,
                        visibility_state=TrackVisibilityState.LOST,
                        last_observed_ts=trk.last_observed_ts,
                        frames_occluded=trk.frames_occluded + 1,
                        movement_history=list(trk.history),
                    )
                )
                del self._tracks[tid]
            else:
                trk.visibility_state = TrackVisibilityState.PREDICTED
                trk.frames_occluded += 1
                trk.confidence = float(
                    trk.base_confidence * math.exp(-self.confidence_decay_rate * occluded_sec)
                )

        # Spawn new tracks from unmatched high-confidence detections, respecting max_people cap
        unmatched_high_dets = [high_dets[j] for j in unmatched_high_d]
        unmatched_high_dets.sort(key=lambda d: d.confidence, reverse=True)
        for det in unmatched_high_dets:
            if len(self._tracks) >= self.max_people:
                # Replace only if an existing track is PREDICTED and weaker? Never drop observed high-conf tracks
                break
            nid = self._next_id
            self._next_id += 1
            tid_str = f"TRACK_{nid:03d}"
            cx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
            cy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
            hist = _extract_torso_hsv_hist(frame_bgr, det.bbox_xyxy) if need_hist else None
            trk = _PersonTrackState(
                numeric_id=nid,
                track_id=tid_str,
                camera_id=self.camera_id,
                kalman=_KalmanBoxTracker(det.bbox_xyxy),
                bbox_xyxy=det.bbox_xyxy,
                confidence=det.confidence,
                base_confidence=det.confidence,
                visibility_state=TrackVisibilityState.OBSERVED,
                last_observed_ts=timestamp,
                last_update_ts=timestamp,
                appearance_hist=hist,
            )
            trk.history.append((timestamp, cx, cy))
            self._tracks[nid] = trk

        active_tracks: List[PersonTrack] = []
        for trk in sorted(self._tracks.values(), key=lambda t: t.numeric_id)[: self.max_people]:
            cx = 0.5 * (trk.bbox_xyxy[0] + trk.bbox_xyxy[2])
            cy = 0.5 * (trk.bbox_xyxy[1] + trk.bbox_xyxy[3])
            active_tracks.append(
                PersonTrack(
                    track_id=trk.track_id,
                    numeric_id=trk.numeric_id,
                    camera_id=trk.camera_id,
                    bbox_xyxy=trk.bbox_xyxy,
                    center_xy=(cx, cy),
                    confidence=trk.confidence,
                    visibility_state=trk.visibility_state,
                    last_observed_ts=trk.last_observed_ts,
                    frames_occluded=trk.frames_occluded,
                    movement_history=list(trk.history),
                )
            )
        return active_tracks, lost_tracks
