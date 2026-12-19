"""Phase 2B pure-NumPy spatial surroundings, coercion, and restraint engine."""

from __future__ import annotations

import collections
from dataclasses import asdict
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from app.core.types import (
    CoercionRelation,
    PersonTrack,
    PoseObservation,
    RestraintSnapshot,
    TrackVisibilityState,
)


def _shoulder_width(track: PersonTrack) -> float:
    if track.pose is not None:
        k = track.pose.keypoints_xy
        sc = track.pose.keypoint_scores
        if sc[5] > 0.25 and sc[6] > 0.25:
            sw = float(np.hypot(k[5, 0] - k[6, 0], k[5, 1] - k[6, 1]))
            if sw > 0.02:
                return sw
    return max(0.03, 0.35 * (track.bbox_xyxy[2] - track.bbox_xyxy[0]))


def _torso_center(track: PersonTrack) -> np.ndarray:
    if track.pose is not None:
        k = track.pose.keypoints_xy
        sc = track.pose.keypoint_scores
        pts = [k[idx] for idx in (5, 6, 11, 12) if sc[idx] > 0.25]
        if len(pts) >= 2:
            return np.mean(np.stack(pts, axis=0), axis=0)
    return np.array(track.center_xy, dtype=np.float32)


def _upper_body_box(track: PersonTrack) -> Tuple[float, float, float, float]:
    """Torso, shoulder, neck, and head region of TRACK_i for physical intrusion checks."""
    x1, y1, x2, y2 = track.bbox_xyxy
    # Cover head down to ~72% of person box height (head + neck + shoulders + torso)
    return (x1, y1, x2, y1 + 0.72 * (y2 - y1))


def _point_in_box(pt: np.ndarray, box: Tuple[float, float, float, float]) -> bool:
    return box[0] <= float(pt[0]) <= box[2] and box[1] <= float(pt[1]) <= box[3]


def _relative_pos_label(dx: float, dy: float) -> str:
    horiz = "right" if dx >= 0 else "left"
    if abs(dy) < 0.04:
        return horiz
    vert = "front" if dy > 0 else "behind"
    return f"{vert}_{horiz}"


class SurroundingsAnalyzer:
    """
    Computes per-track restraint (front/side bound wrists & behind-back bound wrists)
    and pairwise coercion/intrusion/lockstep-dragging context across OBSERVED tracks.
    """

    def __init__(
        self,
        restraint_duration_sec: float = 2.5,
        intrusion_duration_sec: float = 0.5,
        dragging_duration_sec: float = 1.5,
    ) -> None:
        self.restraint_duration_sec = max(0.5, float(restraint_duration_sec))
        self.intrusion_duration_sec = max(0.1, float(intrusion_duration_sec))
        self.dragging_duration_sec = max(0.3, float(dragging_duration_sec))

        # Per-track temporal state
        self._restraint_since: Dict[str, Tuple[str, float]] = {}
        self._prev_inter_wrist: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
        self._center_hist: Dict[str, Deque[Tuple[float, np.ndarray]]] = {}

        # Pairwise temporal state keyed by (target_tid, other_tid)
        self._pair_dist_hist: Dict[Tuple[str, str], Deque[Tuple[float, float]]] = {}
        self._intrusion_since: Dict[Tuple[str, str], float] = {}
        self._dragging_since: Dict[Tuple[str, str], float] = {}

    def prune_stale(self, active_ids: set[str]) -> None:
        for tid in list(self._restraint_since.keys()):
            if tid not in active_ids:
                self._restraint_since.pop(tid, None)
                self._prev_inter_wrist.pop(tid, None)
                self._center_hist.pop(tid, None)
        for pair in list(self._pair_dist_hist.keys()):
            if pair[0] not in active_ids or pair[1] not in active_ids:
                self._pair_dist_hist.pop(pair, None)
                self._intrusion_since.pop(pair, None)
                self._dragging_since.pop(pair, None)

    def _velocity(self, tid: str, center: np.ndarray, ts: float) -> np.ndarray:
        hist = self._center_hist.setdefault(tid, collections.deque(maxlen=40))
        hist.append((ts, center.copy()))
        # Look back ~0.6s for smooth velocity
        for old_ts, old_c in hist:
            dt = ts - old_ts
            if dt >= 0.25:
                return (center - old_c) / dt
        return np.zeros(2, dtype=np.float32)

    def _eval_restraint(self, track: PersonTrack, ts: float) -> RestraintSnapshot:
        snap = RestraintSnapshot(track_id=track.track_id)
        if track.pose is None:
            self._restraint_since.pop(track.track_id, None)
            return snap

        k = track.pose.keypoints_xy
        sc = track.pose.keypoint_scores
        sw = _shoulder_width(track)
        torso_c = _torso_center(track)

        mode = "none"
        if sc[9] >= 0.35 and sc[10] >= 0.35:
            inter_vec = k[9] - k[10]
            inter_dist = float(np.hypot(inter_vec[0], inter_vec[1]))
            norm_dist = inter_dist / sw
            snap.inter_wrist_norm_dist = round(norm_dist, 3)

            prev = self._prev_inter_wrist.get(track.track_id)
            self._prev_inter_wrist[track.track_id] = (inter_vec.copy(), torso_c.copy(), ts)

            relative_static = True
            if prev is not None:
                prev_vec, _prev_torso, prev_ts = prev
                dt = max(1e-3, ts - prev_ts)
                rel_vel = float(np.hypot(inter_vec[0] - prev_vec[0], inter_vec[1] - prev_vec[1])) / (sw * dt)
                # Near-zero relative inter-wrist displacement
                relative_static = rel_vel < 0.35

            if norm_dist < 0.28 and relative_static:
                mode = "front_or_side_bound"

        elif sc[7] >= 0.30 and sc[8] >= 0.30 and sc[5] >= 0.30 and sc[6] >= 0.30:
            # Behind-the-back bound wrists: elbows pulled inward, upper arms angled downward/inward, both wrists occluded
            elbow_dist = float(np.hypot(k[7, 0] - k[8, 0], k[7, 1] - k[8, 1]))
            arms_down_inward = (k[7, 1] > k[5, 1]) and (k[8, 1] > k[6, 1])
            wrists_occluded = (sc[9] < 0.25) and (sc[10] < 0.25)
            if (elbow_dist < 0.95 * sw) and arms_down_inward and wrists_occluded:
                mode = "behind_back_bound"

        if mode != "none":
            prev_mode, since_ts = self._restraint_since.get(track.track_id, (mode, ts))
            if prev_mode != mode:
                since_ts = ts
            self._restraint_since[track.track_id] = (mode, since_ts)
            dur = max(0.0, ts - since_ts)
            snap.restraint_mode = mode
            snap.restraint_duration_sec = round(dur, 2)
            if dur >= self.restraint_duration_sec:
                snap.hands_bound_candidate = True
        else:
            self._restraint_since.pop(track.track_id, None)

        return snap

    @staticmethod
    def _other_hand_points(other: PersonTrack) -> List[np.ndarray]:
        pts: List[np.ndarray] = []
        if other.pose is not None:
            k = other.pose.keypoints_xy
            sc = other.pose.keypoint_scores
            for idx in (9, 10):
                if sc[idx] >= 0.30:
                    pts.append(k[idx])
            if other.pose.wholebody_xy is not None and other.pose.wholebody_scores is not None:
                wb_xy = other.pose.wholebody_xy
                wb_sc = other.pose.wholebody_scores
                if other.pose.left_hand_tethered and wb_sc[91] >= 0.25:
                    pts.append(wb_xy[91])
                    pts.append(wb_xy[100])
                if other.pose.right_hand_tethered and wb_sc[112] >= 0.25:
                    pts.append(wb_xy[112])
                    pts.append(wb_xy[121])
        return pts

    @staticmethod
    def _is_facing(other: PersonTrack, target_center: np.ndarray, other_center: np.ndarray) -> bool:
        if other.pose is not None and other.pose.keypoint_scores[0] >= 0.25:
            nose = other.pose.keypoints_xy[0]
            face_vec = nose - other_center
            to_target = target_center - other_center
            n1 = float(np.linalg.norm(face_vec))
            n2 = float(np.linalg.norm(to_target))
            if n1 > 1e-4 and n2 > 1e-4:
                return float(np.dot(face_vec, to_target) / (n1 * n2)) > 0.25
        return False

    def analyze(self, tracks: List[PersonTrack], timestamp: float) -> Dict[str, Dict[str, Any]]:
        """
        Evaluate restraint and pairwise coercion across all OBSERVED tracks.
        Updates track.restraint and track.coercion_context in place and returns a
        strict track_id-keyed snapshot dict.
        """
        observed = [t for t in tracks if t.visibility_state == TrackVisibilityState.OBSERVED]
        active_ids = {t.track_id for t in observed}
        self.prune_stale(active_ids)

        centers: Dict[str, np.ndarray] = {}
        velocities: Dict[str, np.ndarray] = {}
        shoulders: Dict[str, float] = {}

        for trk in observed:
            c = _torso_center(trk)
            centers[trk.track_id] = c
            velocities[trk.track_id] = self._velocity(trk.track_id, c, timestamp)
            shoulders[trk.track_id] = _shoulder_width(trk)
            trk.restraint = self._eval_restraint(trk, timestamp)
            trk.coercion_context = []

        # Pairwise surroundings & coercion
        for ti in observed:
            ci = centers[ti.track_id]
            vi = velocities[ti.track_id]
            sw_i = shoulders[ti.track_id]
            upper_box_i = _upper_body_box(ti)
            relations: List[CoercionRelation] = []

            for tj in observed:
                if ti.track_id == tj.track_id:
                    continue
                cj = centers[tj.track_id]
                vj = velocities[tj.track_id]
                pair = (ti.track_id, tj.track_id)

                raw_dist = float(np.hypot(cj[0] - ci[0], cj[1] - ci[1]))
                norm_dist = raw_dist / sw_i

                dhist = self._pair_dist_hist.setdefault(pair, collections.deque(maxlen=40))
                dhist.append((timestamp, norm_dist))
                # Approach velocity over 1.0s rolling window (negative = closing in, positive = approaching rate)
                approach_vel = 0.0
                for old_ts, old_d in dhist:
                    dt = timestamp - old_ts
                    if dt >= 0.30 and dt <= 1.25:
                        approach_vel = (old_d - norm_dist) / dt
                        break

                # Physical intrusion / grabbing
                other_pts = self._other_hand_points(tj)
                intruding_now = any(_point_in_box(pt, upper_box_i) for pt in other_pts)
                if intruding_now:
                    since_int = self._intrusion_since.setdefault(pair, timestamp)
                    intr_dur = max(0.0, timestamp - since_int)
                else:
                    self._intrusion_since.pop(pair, None)
                    intr_dur = 0.0
                physical_intrusion = intr_dur >= self.intrusion_duration_sec

                # Lockstep dragging / forced guidance
                sp_i = float(np.linalg.norm(vi))
                sp_j = float(np.linalg.norm(vj))
                cos_sim = (
                    float(np.dot(vi, vj) / (sp_i * sp_j))
                    if sp_i > 0.015 and sp_j > 0.015
                    else 0.0
                )
                lockstep_now = (norm_dist < 1.0) and (sp_i > 0.015) and (sp_j > 0.015) and (cos_sim >= 0.60)
                if lockstep_now:
                    since_drag = self._dragging_since.setdefault(pair, timestamp)
                    drag_dur = max(0.0, timestamp - since_drag)
                else:
                    self._dragging_since.pop(pair, None)
                    drag_dur = 0.0
                lockstep_dragging = drag_dur >= self.dragging_duration_sec

                relations.append(
                    CoercionRelation(
                        other_track_id=tj.track_id,
                        norm_torso_distance=round(norm_dist, 3),
                        approach_velocity=round(approach_vel, 3),
                        relative_position=_relative_pos_label(float(cj[0] - ci[0]), float(cj[1] - ci[1])),
                        facing_target=self._is_facing(tj, ci, cj),
                        physical_intrusion=physical_intrusion,
                        intrusion_duration_sec=round(intr_dur, 2),
                        lockstep_dragging=lockstep_dragging,
                        dragging_duration_sec=round(drag_dur, 2),
                    )
                )

            ti.coercion_context = relations

        # Build strict person-bound structured snapshot keyed by track_id
        snapshot: Dict[str, Dict[str, Any]] = {}
        for trk in observed:
            snapshot[trk.track_id] = {
                "person_count": len(observed),
                "hands": [
                    {
                        "hand_id": s.hand_id,
                        "handedness": s.handedness,
                        "gesture": s.gesture_name,
                        "stage_progress": s.stage_progress,
                        "emergency": s.emergency_triggered,
                    }
                    for s in trk.hand_states
                ],
                "face": asdict(trk.face_distress) if trk.face_distress is not None else None,
                "restraint": asdict(trk.restraint) if trk.restraint is not None else None,
                "relative_surroundings": [asdict(r) for r in trk.coercion_context],
            }
        return snapshot
