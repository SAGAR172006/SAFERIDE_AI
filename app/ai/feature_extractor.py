"""Invariant hand landmark normalization and geometric/temporal feature extraction."""

from __future__ import annotations

import collections
from typing import Deque, Dict, Tuple

import numpy as np

from app.core.types import HandFeatures, RawHandDetection

# MediaPipe 21-landmark joint triplets (A, B, C) -> angle at vertex B
ANGLE_TRIPLETS: Tuple[Tuple[int, int, int], ...] = (
    # Thumb: CMC(1)-MCP(2)-IP(3), MCP(2)-IP(3)-TIP(4), WRIST(0)-CMC(1)-MCP(2)
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    # Index: WRIST(0)-MCP(5)-PIP(6), MCP(5)-PIP(6)-DIP(7), PIP(6)-DIP(7)-TIP(8)
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    # Middle
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    # Ring
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    # Pinky
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
)

FINGERTIP_INDICES = (4, 8, 12, 16, 20)


def compute_joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return angle at vertex b in degrees [0, 180]."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-7 or n2 < 1e-7:
        return 180.0
    cos_val = float(np.dot(v1, v2) / (n1 * n2))
    cos_val = max(-1.0, min(1.0, cos_val))
    return float(np.degrees(np.arccos(cos_val)))


def normalize_landmarks(
    landmarks: np.ndarray,
    handedness: str = "Right",
) -> Tuple[np.ndarray, float, float]:
    """
    Normalize 21x3 landmarks for translation, palm scale, and left/right symmetry.

    Returns:
        normalized_coords: (21, 3) wrist-centered, scale-normalized, canonical right-hand frame
        palm_scale: distance ||p9 - p0|| before scaling
        palm_facing_score: positive when palm faces camera (after handedness mirroring)
    """
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    if pts.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) landmarks, got {pts.shape}")

    wrist = pts[0].copy()
    centered = pts - wrist

    # Canonicalize Left -> Right mirror along X axis
    if handedness.lower().startswith("left"):
        centered[:, 0] = -centered[:, 0]

    palm_scale = float(np.linalg.norm(centered[9, :2]))
    if palm_scale < 1e-5:
        palm_scale = float(np.linalg.norm(centered[9]))
    scale = max(palm_scale, 1e-4)
    normalized = centered / scale

    # Palm normal z via 2D cross product of (wrist->index_mcp) and (wrist->pinky_mcp)
    # In image coords (x right, y down), canonical right hand with palm facing camera
    # has index_mcp(5) to the left of pinky_mcp(17) or vice-versa depending on mirror;
    # compute 2D signed cross product in normalized image plane:
    v_idx = normalized[5]
    v_pnk = normalized[17]
    cross_z = float(v_idx[0] * v_pnk[1] - v_idx[1] * v_pnk[0])
    palm_facing_score = cross_z

    return normalized.astype(np.float32), float(palm_scale), float(palm_facing_score)


class FeatureExtractor:
    """Extracts geometric, angular, and short-horizon motion features per tracked hand."""

    def __init__(self, motion_history_len: int = 30) -> None:
        self._motion_history_len = motion_history_len
        self._wrist_history: Dict[int, Deque[Tuple[float, float, float]]] = {}

    def reset(self) -> None:
        self._wrist_history.clear()

    def prune_tracks(self, active_ids: set[int]) -> None:
        for hid in list(self._wrist_history.keys()):
            if hid not in active_ids:
                del self._wrist_history[hid]

    def extract(
        self,
        hand_id: int,
        detection: RawHandDetection,
        timestamp: float,
    ) -> HandFeatures:
        norm_coords, palm_scale, palm_facing = normalize_landmarks(
            detection.landmarks_norm, detection.handedness
        )

        # Prefer world_landmarks for 3D joint angles when non-degenerate, else normalized coords
        angle_pts = (
            detection.world_landmarks
            if np.linalg.norm(detection.world_landmarks[9] - detection.world_landmarks[0]) > 1e-4
            else norm_coords
        )
        angles = np.array(
            [compute_joint_angle_deg(angle_pts[a], angle_pts[b], angle_pts[c]) for a, b, c in ANGLE_TRIPLETS],
            dtype=np.float32,
        )

        # Finger tip extension ratios (relative to wrist=0 in normalized palm units)
        ext_ratios = np.array(
            [float(np.linalg.norm(norm_coords[tip, :2])) for tip in FINGERTIP_INDICES],
            dtype=np.float32,
        )

        # Thumb tuck ratio: distance from thumb tip (#4) to pinky MCP (#17) & ring MCP (#13)
        d_pinky = float(np.linalg.norm(norm_coords[4, :2] - norm_coords[17, :2]))
        d_ring = float(np.linalg.norm(norm_coords[4, :2] - norm_coords[13, :2]))
        thumb_tuck_ratio = min(d_pinky, d_ring * 1.05)

        # Track wrist velocity and horizontal oscillation (waving cue)
        hist = self._wrist_history.setdefault(
            hand_id, collections.deque(maxlen=self._motion_history_len)
        )
        wx, wy = float(detection.landmarks_norm[0, 0]), float(detection.landmarks_norm[0, 1])
        hist.append((timestamp, wx, wy))

        wrist_velocity = 0.0
        waving_score = 0.0
        if len(hist) >= 2:
            t0, x0, y0 = hist[-2]
            dt = max(1e-3, timestamp - t0)
            wrist_velocity = float(np.hypot(wx - x0, wy - y0) / dt) / max(palm_scale, 0.05)

        if len(hist) >= 8:
            # Count horizontal direction reversals over recent window (normalized by palm scale)
            xs = np.array([item[1] for item in hist], dtype=np.float32)
            ts = np.array([item[0] for item in hist], dtype=np.float32)
            recent_mask = (timestamp - ts) <= 1.6
            xs_recent = xs[recent_mask]
            if len(xs_recent) >= 6:
                diffs = np.diff(xs_recent)
                min_step = 0.12 * max(palm_scale, 0.05)
                signs = [1 if d > min_step else (-1 if d < -min_step else 0) for d in diffs]
                nonzero = [s for s in signs if s != 0]
                reversals = sum(1 for i in range(1, len(nonzero)) if nonzero[i] != nonzero[i - 1])
                span = float(xs_recent.max() - xs_recent.min()) / max(palm_scale, 0.05)
                if reversals >= 2 and span >= 0.45:
                    waving_score = float(min(1.0, reversals / 5.0))

        return HandFeatures(
            hand_id=hand_id,
            handedness=detection.handedness,
            normalized_coords=norm_coords,
            joint_angles_deg=angles,
            thumb_tuck_ratio=float(thumb_tuck_ratio),
            finger_extension_ratios=ext_ratios,
            palm_facing_score=float(palm_facing),
            palm_scale=float(palm_scale),
            wrist_velocity=float(wrist_velocity),
            waving_score=float(waving_score),
            quality_score=float(detection.quality_score),
        )
