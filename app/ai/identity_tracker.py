"""Persistent multi-hand identity tracking across consecutive frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from app.core.types import RawHandDetection, TrackedHand


@dataclass
class _TrackRecord:
    hand_id: int
    last_detection: RawHandDetection
    last_seen_ts: float
    frames_missing: int = 0


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _bbox_center(b: Tuple[float, float, float, float]) -> np.ndarray:
    return np.array([(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5], dtype=np.float32)


class HandIdentityTracker:
    """Assigns stable hand_id values across frames and tolerates brief tracking drops."""

    def __init__(
        self,
        max_interruption_sec: float = 0.35,
        max_center_distance: float = 0.22,
    ) -> None:
        self.max_interruption_sec = max_interruption_sec
        self.max_center_distance = max_center_distance
        self._next_id = 1
        self._tracks: Dict[int, _TrackRecord] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: List[RawHandDetection], timestamp: float) -> List[TrackedHand]:
        # Purge tracks absent longer than allowed interruption window
        expired = [
            hid
            for hid, rec in self._tracks.items()
            if (timestamp - rec.last_seen_ts) > self.max_interruption_sec
        ]
        for hid in expired:
            del self._tracks[hid]

        matched_track_ids = set()
        matched_det_indices = set()
        assignments: List[Tuple[int, int]] = []

        # Build candidate pairs (same handedness preferred strongly)
        candidates: List[Tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            c_det = _bbox_center(det.bbox_norm)
            for hid, rec in self._tracks.items():
                c_trk = _bbox_center(rec.last_detection.bbox_norm)
                dist = float(np.linalg.norm(c_det - c_trk))
                iou = _bbox_iou(det.bbox_norm, rec.last_detection.bbox_norm)
                if dist > self.max_center_distance and iou < 0.05:
                    continue
                hand_penalty = 0.0 if det.handedness == rec.last_detection.handedness else 0.15
                score = dist - 0.35 * iou + hand_penalty
                candidates.append((score, hid, det_idx))

        candidates.sort(key=lambda item: item[0])
        for _, hid, det_idx in candidates:
            if hid in matched_track_ids or det_idx in matched_det_indices:
                continue
            matched_track_ids.add(hid)
            matched_det_indices.add(det_idx)
            assignments.append((hid, det_idx))

        active_hands: List[TrackedHand] = []
        for hid, det_idx in assignments:
            det = detections[det_idx]
            self._tracks[hid] = _TrackRecord(
                hand_id=hid,
                last_detection=det,
                last_seen_ts=timestamp,
                frames_missing=0,
            )
            active_hands.append(TrackedHand(hand_id=hid, detection=det, frames_missing=0, last_seen_ts=timestamp))

        for det_idx, det in enumerate(detections):
            if det_idx in matched_det_indices:
                continue
            hid = self._next_id
            self._next_id += 1
            self._tracks[hid] = _TrackRecord(
                hand_id=hid,
                last_detection=det,
                last_seen_ts=timestamp,
                frames_missing=0,
            )
            active_hands.append(TrackedHand(hand_id=hid, detection=det, frames_missing=0, last_seen_ts=timestamp))

        # Mark temporarily missing tracks
        for hid, rec in self._tracks.items():
            if hid not in matched_track_ids and rec.last_seen_ts < timestamp:
                rec.frames_missing += 1

        active_hands.sort(key=lambda h: h.hand_id)
        return active_hands

    @property
    def active_track_ids(self) -> List[int]:
        return list(self._tracks.keys())
