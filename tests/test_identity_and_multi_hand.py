"""Tests for multi-hand identity isolation, brief tracking loss, and cross-hand non-interference."""

from __future__ import annotations

from app.ai.feature_extractor import FeatureExtractor
from app.ai.hybrid_classifier import HybridGestureClassifier
from app.ai.identity_tracker import HandIdentityTracker
from app.ai.state_machine import StateMachineConfig
from app.core.types import RecognitionEngineMode
from tests.synthetic_landmarks import make_detection


def test_multiple_hands_do_not_cross_contaminate_stages():
    id_tracker = HandIdentityTracker(max_interruption_sec=0.35)
    ext = FeatureExtractor()
    clf = HybridGestureClassifier(
        mode=RecognitionEngineMode.RULE_BASED,
        fsm_config=StateMachineConfig(min_stage_stability_sec=0.10, gesture_sequence_window_sec=3.0),
    )

    # Hand A (left side) performs Stage 1 + Stage 2, while Hand B (right side) performs Stage 3 fist.
    # Neither hand completes all 3 stages -> MUST NOT trigger emergency.
    steps = [
        (0.00, "open_palm", "closed_fist_outside"),
        (0.15, "open_palm", "closed_fist_outside"),
        (0.30, "thumb_tucked", "fingers_closed_sfh"),
        (0.45, "thumb_tucked", "fingers_closed_sfh"),
    ]
    for ts, pose_left, pose_right in steps:
        d_left = make_detection(pose_left, handedness="Left", offset_x=0.22)
        d_right = make_detection(pose_right, handedness="Right", offset_x=0.22)
        tracked = id_tracker.update([d_left, d_right], ts)
        assert len(tracked) == 2
        feats = [ext.extract(th.hand_id, th.detection, ts) for th in tracked]
        snaps, _, _, _ = clf.evaluate(feats, ts)
        assert not any(s.emergency_triggered for s in snaps)


def test_temporary_tracking_loss_preserves_identity_and_sequence():
    id_tracker = HandIdentityTracker(max_interruption_sec=0.40)
    ext = FeatureExtractor()
    clf = HybridGestureClassifier(
        mode=RecognitionEngineMode.RULE_BASED,
        fsm_config=StateMachineConfig(
            min_stage_stability_sec=0.10,
            max_tracking_interruption_sec=0.40,
            gesture_sequence_window_sec=3.0,
        ),
    )

    # Stage 1 -> Stage 2 -> brief 0.20s dropout -> Stage 3 -> must still succeed on same hand_id
    timeline = [
        (0.00, "open_palm"),
        (0.15, "open_palm"),
        (0.30, "thumb_tucked"),
        (0.45, "thumb_tucked"),
        (0.55, None),  # frame drop
        (0.65, None),  # frame drop (0.20s gap < 0.40s)
        (0.70, "fingers_closed_sfh"),
        (0.85, "fingers_closed_sfh"),
    ]
    triggered = False
    seen_ids = set()
    for ts, pose in timeline:
        dets = [make_detection(pose)] if pose else []
        tracked = id_tracker.update(dets, ts)
        active = set(id_tracker.active_track_ids)
        clf.prune_stale(active, ts)
        for th in tracked:
            seen_ids.add(th.hand_id)
        feats = [ext.extract(th.hand_id, th.detection, ts) for th in tracked]
        snaps, _, _, _ = clf.evaluate(feats, ts)
        if any(s.emergency_triggered for s in snaps):
            triggered = True

    assert len(seen_ids) == 1
    assert triggered is True
