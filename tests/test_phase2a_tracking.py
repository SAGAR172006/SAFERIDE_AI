"""Phase 2A tests: Multi-USB camera manager, ByteTrack/BoT-SORT, 5-person cap, occlusion, and per-person FSM isolation."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from app.ai.hand_tracker import HandTracker
from app.camera.camera_manager import CameraManager, CameraProfile
from app.camera.usb_discovery import discover_usb_cameras
from app.core.config import ConfigManager
from app.core.types import PersonDetection, RawHandDetection, TrackVisibilityState
from app.vision.multi_person_tracker import MultiPersonTracker, TrackerAlgorithm
from app.vision.person_pipeline import MultiPersonVisionPipeline
from app.vision.preprocessing import FramePreprocessor
from tests.synthetic_landmarks import make_detection


class _MockPersonDetector:
    def __init__(self, script_by_step: List[List[PersonDetection]]) -> None:
        self._script = script_by_step
        self._idx = 0

    def detect(self, frame_bgr: np.ndarray, timestamp: float, camera_id: str = "CAM_01") -> List[PersonDetection]:
        if self._idx >= len(self._script):
            return []
        dets = self._script[self._idx]
        self._idx += 1
        return dets


class _MockHandTracker:
    def __init__(self, dets_by_call: List[List[RawHandDetection]]) -> None:
        self._dets = dets_by_call
        self._idx = 0

    def detect(self, frame_bgr: np.ndarray, timestamp_sec: float) -> List[RawHandDetection]:
        if self._idx >= len(self._dets):
            return []
        out = self._dets[self._idx]
        self._idx += 1
        return out


def test_camera_manager_profiles_and_active_skip():
    mgr = CameraManager()
    assert CameraManager.make_camera_id(0) == "CAM_01"
    assert CameraManager.make_camera_id(1) == "CAM_02"
    mgr.configure_cameras([
        CameraProfile(camera_id="CAM_01", device_index=0, label="Front Cabin"),
        CameraProfile(camera_id="CAM_02", device_index=1, label="Rear Cabin", enabled=False),
    ])
    assert mgr.get_camera_ids() == ["CAM_01"]

    # Skipping active index 0 avoids touching open capture handle
    devs = discover_usb_cameras(max_probe=1, active_indices={0}, active_names={0: "Mock Active Cam"})
    assert len(devs) == 1
    assert devs[0].name == "Mock Active Cam"


def test_preprocessing_preserves_raw_frame_in_low_light():
    raw = np.full((240, 320, 3), 20, dtype=np.uint8)
    raw_copy = raw.copy()
    prep = FramePreprocessor(enable_clahe_in_low_light=True, low_light_threshold=55.0)
    enh, report = prep.assess_and_prepare(raw)
    assert report.is_low_light is True
    assert np.array_equal(raw, raw_copy)  # Original frame untouched
    assert enh is not raw


def test_tracker_enforces_five_person_cap_and_temporary_ids():
    tracker = MultiPersonTracker(camera_id="CAM_01", algorithm=TrackerAlgorithm.BYTETRACK, max_people=5)
    dets = [
        PersonDetection(bbox_xyxy=(0.05 + i * 0.13, 0.2, 0.15 + i * 0.13, 0.9), confidence=0.9 - i * 0.05, timestamp=1.0)
        for i in range(7)
    ]
    active, lost = tracker.update(dets, timestamp=1.0)
    assert len(active) == 5
    assert len(lost) == 0
    assert [t.track_id for t in active] == ["TRACK_001", "TRACK_002", "TRACK_003", "TRACK_004", "TRACK_005"]
    assert all(t.visibility_state == TrackVisibilityState.OBSERVED for t in active)


def test_tracker_occlusion_observed_predicted_decay_and_lost():
    tracker = MultiPersonTracker(
        camera_id="CAM_01",
        algorithm=TrackerAlgorithm.BYTETRACK,
        max_people=5,
        max_occlusion_sec=0.5,
        confidence_decay_rate=1.5,
    )
    det = PersonDetection(bbox_xyxy=(0.3, 0.2, 0.5, 0.9), confidence=0.90, timestamp=0.0)
    active, _ = tracker.update([det], timestamp=0.0)
    assert len(active) == 1
    assert active[0].visibility_state == TrackVisibilityState.OBSERVED
    init_conf = active[0].confidence

    # Occluded at t=0.2s -> PREDICTED with decayed confidence
    active_p1, _ = tracker.update([], timestamp=0.2)
    assert len(active_p1) == 1
    assert active_p1[0].visibility_state == TrackVisibilityState.PREDICTED
    assert active_p1[0].confidence < init_conf

    # Reacquired at t=0.35s -> OBSERVED again with same temporary ID
    det_reacq = PersonDetection(bbox_xyxy=(0.31, 0.2, 0.51, 0.9), confidence=0.88, timestamp=0.35)
    active_r, _ = tracker.update([det_reacq], timestamp=0.35)
    assert len(active_r) == 1
    assert active_r[0].track_id == "TRACK_001"
    assert active_r[0].visibility_state == TrackVisibilityState.OBSERVED

    # Occluded beyond max_occlusion_sec (0.5s) -> expires to LOST
    active_end, lost = tracker.update([], timestamp=1.0)
    assert len(active_end) == 0
    assert len(lost) == 1
    assert lost[0].visibility_state == TrackVisibilityState.LOST


def test_botsort_crossing_people_maintain_distinct_ids():
    tracker = MultiPersonTracker(camera_id="CAM_01", algorithm=TrackerAlgorithm.BOTSORT, max_people=5)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Person 1 red shirt on left, Person 2 blue shirt on right
    frame[60:180, 30:80] = (20, 20, 220)
    frame[60:180, 220:270] = (220, 40, 20)

    d1 = PersonDetection(bbox_xyxy=(0.08, 0.2, 0.28, 0.85), confidence=0.92, timestamp=0.0)
    d2 = PersonDetection(bbox_xyxy=(0.68, 0.2, 0.88, 0.85), confidence=0.90, timestamp=0.0)
    t0, _ = tracker.update([d1, d2], timestamp=0.0, frame_bgr=frame)
    assert len(t0) == 2

    # Move slightly toward center
    frame2 = np.zeros((240, 320, 3), dtype=np.uint8)
    frame2[60:180, 60:110] = (20, 20, 220)
    frame2[60:180, 190:240] = (220, 40, 20)
    d1_m = PersonDetection(bbox_xyxy=(0.18, 0.2, 0.38, 0.85), confidence=0.91, timestamp=0.1)
    d2_m = PersonDetection(bbox_xyxy=(0.58, 0.2, 0.78, 0.85), confidence=0.89, timestamp=0.1)
    t1, _ = tracker.update([d1_m, d2_m], timestamp=0.1, frame_bgr=frame2)
    assert [t.track_id for t in t1] == ["TRACK_001", "TRACK_002"]


def test_per_person_isolated_fsm_and_predicted_track_safety():
    # Two people side-by-side: TRACK_001 does open_palm + thumb_tuck; TRACK_002 does fingers_closed_sfh.
    # Must NOT trigger an emergency across people!
    p1 = PersonDetection(bbox_xyxy=(0.05, 0.1, 0.45, 0.9), confidence=0.95, timestamp=0.0)
    p2 = PersonDetection(bbox_xyxy=(0.55, 0.1, 0.95, 0.9), confidence=0.95, timestamp=0.0)

    person_script = [
        [p1, p2], [p1, p2], [p1, p2], [p1, p2],
        # Step 4: p1 occluded (PREDICTED), p2 observed -> p1 must not advance FSM while predicted
        [p2],
    ]
    hand_calls = [
        # Step 0: p1=open_palm, p2=closed_fist_outside
        [make_detection("open_palm")], [make_detection("closed_fist_outside")],
        # Step 1: p1=open_palm (held), p2=closed_fist_outside
        [make_detection("open_palm")], [make_detection("closed_fist_outside")],
        # Step 2: p1=thumb_tucked, p2=fingers_closed_sfh
        [make_detection("thumb_tucked")], [make_detection("fingers_closed_sfh")],
        # Step 3: p1=thumb_tucked (held), p2=fingers_closed_sfh
        [make_detection("thumb_tucked")], [make_detection("fingers_closed_sfh")],
        # Step 4: only p2 is observed -> 1 hand call
        [make_detection("fingers_closed_sfh")],
    ]
    pipeline = MultiPersonVisionPipeline(
        camera_id="CAM_01",
        hand_tracker=_MockHandTracker(hand_calls),  # type: ignore[arg-type]
        person_detector=_MockPersonDetector(person_script),  # type: ignore[arg-type]
        tracker_algorithm=TrackerAlgorithm.BYTETRACK,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for step in range(5):
        out = pipeline.process_frame(frame, timestamp=step * 0.16)
        assert len(out.emergency_events) == 0
        if step == 4:
            p1_trk = [t for t in out.person_tracks if t.track_id == "TRACK_001"][0]
            assert p1_trk.visibility_state == TrackVisibilityState.PREDICTED
            assert len(p1_trk.hands) == 0  # Predicted tracks must not observe hands


def test_real_yolo_and_mediapipe_image_mode_smoke():
    cfg = ConfigManager().config
    yolo_path = cfg.resolve_yolo_model()
    mp_path = cfg.resolve_mediapipe_model()
    if not yolo_path.exists() or not mp_path.exists():
        return

    from app.vision.person_detector import PersonDetector

    det = PersonDetector(model_path=yolo_path, imgsz=416, device="cpu")
    ht = HandTracker(model_path=mp_path, running_mode="IMAGE")
    pipeline = MultiPersonVisionPipeline(
        camera_id="CAM_01",
        hand_tracker=ht,
        person_detector=det,
    )
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    out = pipeline.process_frame(blank, timestamp=0.1)
    assert out.camera_id == "CAM_01"
    assert len(out.person_tracks) == 0
    ht.close()
