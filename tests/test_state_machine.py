"""Tests for Signal for Help FSM transitions, normal gestures, incomplete rejection, and cooldown."""

from __future__ import annotations

from app.ai.feature_extractor import FeatureExtractor
from app.ai.state_machine import GestureStateMachine, StateMachineConfig
from app.core.types import FSMState, GestureClassification
from tests.synthetic_landmarks import make_detection


def _run_sequence(poses_with_times, cfg=None):
    fsm = GestureStateMachine(cfg or StateMachineConfig(min_stage_stability_sec=0.10, gesture_sequence_window_sec=3.0))
    ext = FeatureExtractor()
    results = []
    for pose, ts in poses_with_times:
        det = make_detection(pose)
        feat = ext.extract(1, det, ts)
        results.append(fsm.update(feat, ts))
    return results


def test_valid_signal_for_help_sequence_triggers_once_then_cooldown():
    seq = [
        ("open_palm", 0.00),
        ("open_palm", 0.15),
        ("thumb_tucked", 0.30),
        ("thumb_tucked", 0.45),
        ("fingers_closed_sfh", 0.60),
        ("fingers_closed_sfh", 0.75),
        ("fingers_closed_sfh", 0.95),  # Held fist must NOT re-trigger
    ]
    res = _run_sequence(seq)
    triggers = [r for r in res if r.emergency_triggered]
    assert len(triggers) == 1
    assert triggers[0].classification == GestureClassification.EMERGENCY
    assert res[-1].fsm_state == FSMState.COOLDOWN


def test_normal_gestures_never_trigger_emergency():
    for pose in ("open_palm", "closed_fist_outside", "thumbs_up", "victory", "pointing"):
        seq = [(pose, t * 0.15) for t in range(10)]
        res = _run_sequence(seq)
        assert not any(r.emergency_triggered for r in res), f"False trigger on {pose}"
        assert all(r.classification == GestureClassification.NORMAL for r in res)


def test_incomplete_sequence_skipping_thumb_tuck_is_rejected():
    seq = [
        ("open_palm", 0.00),
        ("open_palm", 0.15),
        ("fingers_closed_sfh", 0.30),
        ("fingers_closed_sfh", 0.45),
    ]
    res = _run_sequence(seq)
    assert not any(r.emergency_triggered for r in res)
    assert any(r.classification == GestureClassification.UNCONFIRMED for r in res)


def test_incorrect_gesture_order_reversed_is_rejected():
    seq = [
        ("fingers_closed_sfh", 0.00),
        ("fingers_closed_sfh", 0.15),
        ("thumb_tucked", 0.30),
        ("thumb_tucked", 0.45),
        ("open_palm", 0.60),
        ("open_palm", 0.75),
    ]
    res = _run_sequence(seq)
    assert not any(r.emergency_triggered for r in res)


def test_expired_sequence_window_resets_cleanly():
    cfg = StateMachineConfig(min_stage_stability_sec=0.10, gesture_sequence_window_sec=1.0)
    seq = [
        ("open_palm", 0.00),
        ("open_palm", 0.15),
        ("thumb_tucked", 0.30),
        ("thumb_tucked", 0.45),
        # Wait > 1.0s from sequence start -> expires before closing
        ("fingers_closed_sfh", 1.50),
        ("fingers_closed_sfh", 1.65),
    ]
    res = _run_sequence(seq, cfg=cfg)
    assert not any(r.emergency_triggered for r in res)


def test_repeated_waving_logs_experimental_cue_without_emergency():
    fsm = GestureStateMachine(StateMachineConfig(min_stage_stability_sec=0.10))
    ext = FeatureExtractor()
    offsets = [-0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25, -0.25, 0.25]
    res = []
    for i, ox in enumerate(offsets):
        ts = i * 0.12
        det = make_detection("open_palm", offset_x=ox)
        feat = ext.extract(1, det, ts)
        res.append(fsm.update(feat, ts))
    assert not any(r.emergency_triggered for r in res)
    assert any(r.waving_cue and r.classification == GestureClassification.EXPERIMENTAL_CUE for r in res)
