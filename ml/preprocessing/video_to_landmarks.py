"""Extract MediaPipe HandLandmarker sequences from prerecorded video files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.ai.feature_extractor import FeatureExtractor
from app.ai.hand_tracker import HandTracker
from app.ai.identity_tracker import HandIdentityTracker


def extract_landmarks_from_video(
    video_path: Path,
    mediapipe_model_path: Path,
    max_num_hands: int = 1,
    min_detection_confidence: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]:
    """
    Process a video file and extract primary hand's (features, landmarks, timestamps, handedness, fps).
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    tracker = HandTracker(
        model_path=mediapipe_model_path,
        max_num_hands=max_num_hands,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode="VIDEO",
    )
    id_tracker = HandIdentityTracker()
    feat_extractor = FeatureExtractor()

    features_by_hand: Dict[int, List[np.ndarray]] = {}
    lms_by_hand: Dict[int, List[np.ndarray]] = {}
    ts_by_hand: Dict[int, List[float]] = {}
    handed_by_hand: Dict[int, str] = {}

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts = frame_idx / fps
            frame_idx += 1
            dets = tracker.detect(frame, ts)
            tracked = id_tracker.update(dets, ts)
            for th in tracked:
                hf = feat_extractor.extract(th.hand_id, th.detection, ts)
                features_by_hand.setdefault(th.hand_id, []).append(hf.to_feature_vector())
                lms_by_hand.setdefault(th.hand_id, []).append(th.detection.landmarks_norm)
                ts_by_hand.setdefault(th.hand_id, []).append(ts)
                handed_by_hand[th.hand_id] = th.detection.handedness
    finally:
        cap.release()
        tracker.close()

    if not features_by_hand:
        raise ValueError(f"No hands detected in video: {video_path}")

    primary_id = max(features_by_hand.keys(), key=lambda hid: len(features_by_hand[hid]))
    return (
        np.stack(features_by_hand[primary_id], axis=0).astype(np.float32),
        np.stack(lms_by_hand[primary_id], axis=0).astype(np.float32),
        np.asarray(ts_by_hand[primary_id], dtype=np.float64),
        handed_by_hand[primary_id],
        fps,
    )
