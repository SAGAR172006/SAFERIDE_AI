"""Repeatable prerecorded-video regression & false-alarms-per-hour evaluation runner."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.feature_extractor import FeatureExtractor
from app.ai.hand_tracker import HandTracker
from app.ai.hybrid_classifier import HybridGestureClassifier
from app.ai.identity_tracker import HandIdentityTracker
from app.ai.state_machine import StateMachineConfig
from app.core.config import ConfigManager
from app.core.types import RecognitionEngineMode


def evaluate_video_file(
    video_path: Path,
    engine_mode: str = "rule_based",
    model_path: Path | None = None,
) -> dict:
    cfg = ConfigManager().config
    mp_path = cfg.resolve_mediapipe_model()
    tracker = HandTracker(
        model_path=mp_path,
        max_num_hands=cfg.max_num_hands,
        min_hand_detection_confidence=cfg.min_hand_detection_confidence,
        min_hand_presence_confidence=cfg.min_hand_presence_confidence,
        min_tracking_confidence=cfg.min_tracking_confidence,
        running_mode="VIDEO",
    )
    id_tracker = HandIdentityTracker(max_interruption_sec=cfg.max_tracking_interruption_sec)
    feat_extractor = FeatureExtractor()
    classifier = HybridGestureClassifier(
        mode=RecognitionEngineMode(engine_mode),
        fsm_config=StateMachineConfig(
            gesture_sequence_window_sec=cfg.gesture_sequence_window_sec,
            min_stage_stability_sec=cfg.min_stage_stability_sec,
            max_tracking_interruption_sec=cfg.max_tracking_interruption_sec,
            duplicate_alert_cooldown_sec=cfg.duplicate_alert_cooldown_sec,
        ),
        model_path=model_path,
        confidence_threshold=cfg.trained_model_confidence_threshold,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        tracker.close()
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_idx = 0
    emergency_events = []
    latencies_ms = []
    waving_cues = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts = frame_idx / fps
            frame_idx += 1
            t0 = time.perf_counter()
            dets = tracker.detect(frame, ts)
            tracked = id_tracker.update(dets, ts)
            active_ids = set(id_tracker.active_track_ids)
            feat_extractor.prune_tracks(active_ids)
            classifier.prune_stale(active_ids, ts)
            feats = [feat_extractor.extract(th.hand_id, th.detection, ts) for th in tracked]
            snaps, _, _, _ = classifier.evaluate(feats, ts)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            for s in snaps:
                if s.waving_cue:
                    waving_cues += 1
                if s.emergency_triggered:
                    emergency_events.append({
                        "frame": frame_idx,
                        "timestamp_sec": round(ts, 3),
                        "hand_id": s.hand_id,
                        "gesture": s.gesture_name,
                        "rule_agreement": s.rule_agreement,
                    })
    finally:
        cap.release()
        tracker.close()

    duration_sec = frame_idx / fps
    hours = duration_sec / 3600.0
    return {
        "video": str(video_path),
        "frames_processed": frame_idx,
        "fps": fps,
        "duration_sec": round(duration_sec, 2),
        "engine": classifier.effective_mode_label,
        "emergency_triggers": len(emergency_events),
        "triggers_per_hour_if_negative": round(len(emergency_events) / hours, 2) if hours > 0 else 0.0,
        "waving_cue_frames": waving_cues,
        "avg_inference_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
        "events": emergency_events,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeRide AI prerecorded video regression runner")
    parser.add_argument("video", type=Path, help="Path to MP4/AVI test video")
    parser.add_argument("--engine", default="rule_based", choices=["rule_based", "trained_model", "hybrid"])
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()
    report = evaluate_video_file(args.video, args.engine, args.model)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
