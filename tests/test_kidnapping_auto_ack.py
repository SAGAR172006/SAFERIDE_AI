"""Option A & Phase 2B tests: anatomical tethering, restraint/face distress, VLM fallback, and auto-ack."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from app.ai.vlm_verifier import AsyncVLMVerifier, render_set_of_mark
from app.core.config import AppConfig
from app.core.event_bus import EventBus
from app.core.types import PersonTrack, PoseObservation, TrackVisibilityState
from app.database.connection import DatabaseManager
from app.database.repositories import EvidenceRepository, IncidentRepository, SessionRepository
from app.evidence.storage import LocalEvidenceStore, compute_sha256
from app.incidents.manager import IncidentManager
from app.incidents.schemas import IncidentStatus
from app.location.gps_provider import LocationService
from app.vision.face_distress import FaceDistressAnalyzer
from app.vision.pose_estimator import verify_anatomical_tethering
from app.vision.preprocessing import FrameQualityReport
from app.vision.surroundings_analyzer import SurroundingsAnalyzer
from app.workers.monitoring_worker import MonitoringWorker


def _make_wholebody_pose(
    shoulder_l: tuple[float, float],
    shoulder_r: tuple[float, float],
    elbow_l: tuple[float, float],
    elbow_r: tuple[float, float],
    wrist_l: tuple[float, float],
    wrist_r: tuple[float, float],
    face_center: tuple[float, float],
    face_conf: float = 0.85,
    wrist_conf: float = 0.85,
    elbow_conf: float = 0.85,
    ear_conf: float = 0.20,
    nose_conf: float = 0.85,
) -> PoseObservation:
    wb_xy = np.zeros((133, 2), dtype=np.float32)
    wb_sc = np.zeros((133,), dtype=np.float32)

    wb_xy[0] = face_center
    wb_sc[0] = nose_conf
    wb_xy[1] = (face_center[0] - 0.01, face_center[1] - 0.01)
    wb_xy[2] = (face_center[0] + 0.01, face_center[1] - 0.01)
    wb_sc[1] = nose_conf
    wb_sc[2] = nose_conf
    wb_xy[3] = (face_center[0] - 0.03, face_center[1])
    wb_xy[4] = (face_center[0] + 0.03, face_center[1])
    wb_sc[3] = ear_conf
    wb_sc[4] = ear_conf

    wb_xy[5], wb_sc[5] = shoulder_l, 0.90
    wb_xy[6], wb_sc[6] = shoulder_r, 0.90
    wb_xy[7], wb_sc[7] = elbow_l, elbow_conf
    wb_xy[8], wb_sc[8] = elbow_r, elbow_conf
    wb_xy[9], wb_sc[9] = wrist_l, wrist_conf
    wb_xy[10], wb_sc[10] = wrist_r, wrist_conf

    # 68 face keypoints around face_center
    for i in range(23, 91):
        wb_xy[i] = (face_center[0] + ((i % 7) - 3) * 0.005, face_center[1] + (((i - 23) // 7) - 4) * 0.004)
        wb_sc[i] = face_conf

    # Left hand 91..111 tethered at wrist_l
    for i in range(91, 112):
        wb_xy[i] = (wrist_l[0] + (i - 91) * 0.001, wrist_l[1])
        wb_sc[i] = wrist_conf

    # Right hand 112..132 tethered at wrist_r
    for i in range(112, 133):
        wb_xy[i] = (wrist_r[0] + (i - 112) * 0.001, wrist_r[1])
        wb_sc[i] = wrist_conf

    return PoseObservation(
        keypoints_xy=wb_xy[:17].copy(),
        keypoint_scores=wb_sc[:17].copy(),
        backend="rtmw_wholebody",
        confidence=0.85,
        wholebody_xy=wb_xy,
        wholebody_scores=wb_sc,
    )


def test_anatomical_tethering_rejects_cross_person_leakage() -> None:
    p1 = _make_wholebody_pose(
        shoulder_l=(0.25, 0.35), shoulder_r=(0.35, 0.35),
        elbow_l=(0.24, 0.45), elbow_r=(0.36, 0.45),
        wrist_l=(0.25, 0.55), wrist_r=(0.35, 0.55),
        face_center=(0.30, 0.22),
    )
    # Deliberately leak TRACK_002's right hand cluster onto TRACK_001's crop far from TRACK_001's wrist
    assert p1.wholebody_xy is not None and p1.wholebody_scores is not None
    p1.wholebody_xy[112:133] = np.array([0.44, 0.55], dtype=np.float32)
    p1.wholebody_scores[112:133] = 0.45

    p2 = _make_wholebody_pose(
        shoulder_l=(0.32, 0.35), shoulder_r=(0.44, 0.35),
        elbow_l=(0.31, 0.45), elbow_r=(0.44, 0.45),
        wrist_l=(0.32, 0.55), wrist_r=(0.44, 0.55),
        face_center=(0.38, 0.22),
    )

    t1 = PersonTrack("TRACK_001", 1, "CAM_01", (0.18, 0.15, 0.42, 0.85), (0.30, 0.50), 0.9, TrackVisibilityState.OBSERVED, 1.0, pose=p1)
    t2 = PersonTrack("TRACK_002", 2, "CAM_01", (0.24, 0.15, 0.50, 0.85), (0.37, 0.50), 0.9, TrackVisibilityState.OBSERVED, 1.0, pose=p2)
    verify_anatomical_tethering([t1, t2], iou_threshold=0.15)

    assert t1.pose is not None and t1.pose.right_hand_tethered is False
    assert float(np.mean(t1.pose.wholebody_scores[112:133])) == 0.0
    assert t2.pose is not None and t2.pose.right_hand_tethered is True


def test_face_covered_and_back_of_head_guard() -> None:
    analyzer = FaceDistressAnalyzer(enabled=True, face_covered_duration_sec=2.0, load_onnx_model=False)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    qual = FrameQualityReport(mean_luma=120.0, blur_laplacian_var=100.0, is_low_light=False, is_overexposed=False, is_blurry=False, quality_factor=1.0)

    # Full face occluded (ears NOT both visible, face_conf=0.05) for >= 2.0s
    p_occ = _make_wholebody_pose(
        shoulder_l=(0.40, 0.40), shoulder_r=(0.60, 0.40),
        elbow_l=(0.38, 0.52), elbow_r=(0.62, 0.52),
        wrist_l=(0.40, 0.62), wrist_r=(0.60, 0.62),
        face_center=(0.50, 0.28),
        face_conf=0.05, ear_conf=0.10, nose_conf=0.05,
    )
    p_occ.face_binding_status = "unverified_or_occluded"
    trk = PersonTrack("TRACK_001", 1, "CAM_01", (0.35, 0.15, 0.65, 0.85), (0.50, 0.50), 0.9, TrackVisibilityState.OBSERVED, 1.0, pose=p_occ)

    s0 = analyzer.analyze_track(frame, trk, qual, 1.0)
    assert s0.face_covered_candidate is False
    s2 = analyzer.analyze_track(frame, trk, qual, 3.2)
    assert s2.face_covered_candidate is True
    assert s2.face_covered_reason == "full_face_occluded"

    # Back turned guard: ears visible symmetrically (>=0.40), nose/eyes absent
    p_back = _make_wholebody_pose(
        shoulder_l=(0.40, 0.40), shoulder_r=(0.60, 0.40),
        elbow_l=(0.38, 0.52), elbow_r=(0.62, 0.52),
        wrist_l=(0.40, 0.62), wrist_r=(0.60, 0.62),
        face_center=(0.50, 0.28),
        face_conf=0.05, ear_conf=0.70, nose_conf=0.05,
    )
    p_back.face_binding_status = "unverified_or_occluded"
    trk_back = PersonTrack("TRACK_002", 2, "CAM_01", (0.35, 0.15, 0.65, 0.85), (0.50, 0.50), 0.9, TrackVisibilityState.OBSERVED, 1.0, pose=p_back)
    analyzer.analyze_track(frame, trk_back, qual, 1.0)
    sb = analyzer.analyze_track(frame, trk_back, qual, 3.2)
    assert sb.face_covered_reason == "possible_back_turned"


def test_surroundings_restraint_and_coercion() -> None:
    eng = SurroundingsAnalyzer(restraint_duration_sec=2.5, intrusion_duration_sec=0.5, dragging_duration_sec=1.5)

    # TRACK_001 has wrists bound in front (<0.28 * shoulder_width), TRACK_002 reaches into TRACK_001's upper body
    for t in (0.0, 0.6, 1.6, 2.6):
        dx = 0.03 * t
        p1 = _make_wholebody_pose(
            shoulder_l=(0.30 + dx, 0.35), shoulder_r=(0.44 + dx, 0.35),
            elbow_l=(0.31 + dx, 0.46), elbow_r=(0.43 + dx, 0.46),
            wrist_l=(0.36 + dx, 0.50), wrist_r=(0.37 + dx, 0.50),
            face_center=(0.37 + dx, 0.22),
        )
        p2 = _make_wholebody_pose(
            shoulder_l=(0.42 + dx, 0.35), shoulder_r=(0.56 + dx, 0.35),
            elbow_l=(0.39 + dx, 0.44), elbow_r=(0.55 + dx, 0.44),
            wrist_l=(0.37 + dx, 0.38), wrist_r=(0.55 + dx, 0.52),  # left wrist inside TRACK_001 torso
            face_center=(0.49 + dx, 0.22),
        )
        t1 = PersonTrack("TRACK_001", 1, "CAM_01", (0.26 + dx, 0.15, 0.46 + dx, 0.85), (0.36 + dx, 0.50), 0.9, TrackVisibilityState.OBSERVED, t, pose=p1)
        t2 = PersonTrack("TRACK_002", 2, "CAM_01", (0.40 + dx, 0.15, 0.60 + dx, 0.85), (0.50 + dx, 0.50), 0.9, TrackVisibilityState.OBSERVED, t, pose=p2)
        snap = eng.analyze([t1, t2], t)

    assert "TRACK_001" in snap and "TRACK_002" in snap
    assert t1.restraint is not None and t1.restraint.hands_bound_candidate is True
    assert t1.restraint.restraint_mode == "front_or_side_bound"
    assert any(r.physical_intrusion for r in t1.coercion_context)
    assert any(r.lockstep_dragging for r in t1.coercion_context)


def test_vlm_timeout_and_disabled_deterministic_fallback() -> None:
    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    p1 = _make_wholebody_pose(
        shoulder_l=(0.30, 0.35), shoulder_r=(0.44, 0.35),
        elbow_l=(0.31, 0.46), elbow_r=(0.43, 0.46),
        wrist_l=(0.36, 0.50), wrist_r=(0.37, 0.50),
        face_center=(0.37, 0.22),
    )
    t1 = PersonTrack("TRACK_001", 1, "CAM_01", (0.26, 0.15, 0.46, 0.85), (0.36, 0.50), 0.9, TrackVisibilityState.OBSERVED, 1.0, pose=p1)
    eng = SurroundingsAnalyzer(restraint_duration_sec=0.5)
    snap0 = eng.analyze([t1], 0.0)
    snap1 = eng.analyze([t1], 0.6)
    assert t1.restraint is not None and t1.restraint.hands_bound_candidate is True

    # 1. Disabled VLM -> >= 4.0s deterministic fallback
    v_dis = AsyncVLMVerifier(enabled=False, fallback_duration_sec=4.0, dispatch_cooldown_sec=5.0)
    assert v_dis.evaluate_and_dispatch("CAM_01", frame, [t1], snap1, 1.0) is None
    res_dis = v_dis.evaluate_and_dispatch("CAM_01", frame, [t1], snap1, 5.2)
    assert res_dis is not None
    assert res_dis.used_fallback is True
    assert res_dis.fallback_reason == "vlm_disabled_deterministic_fallback"
    assert res_dis.kidnapping_or_coercion_detected is True

    # 2. VLM timeout -> deterministic fallback
    def _slow_vlm(*_args) -> str:
        time.sleep(0.5)
        return "{}"

    results = []
    v_to = AsyncVLMVerifier(
        enabled=True,
        timeout_sec=0.05,
        dispatch_cooldown_sec=1.0,
        vlm_infer_fn=_slow_vlm,
        on_verified=results.append,
    )
    v_to.start()
    try:
        v_to.evaluate_and_dispatch("CAM_01", frame, [t1], snap1, 10.0)
        deadline = time.monotonic() + 3.0
        while not results and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        v_to.stop()
    assert len(results) == 1
    assert results[0].used_fallback is True
    assert "vlm_timeout" in (results[0].fallback_reason or "")


def test_kidnapping_auto_ack_sha256_gps_none_and_cooldown(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test.db")
    inc_repo = IncidentRepository(db)
    ev_repo = EvidenceRepository(db)
    ses_repo = SessionRepository(db)
    bus = EventBus()
    inc_mgr = IncidentManager(inc_repo, event_bus=bus, cooldown_sec=15.0)
    store = LocalEvidenceStore(root_dir=tmp_path / "SafeRide_Data")
    loc = LocationService()  # Returns None (unavailable)

    cfg = AppConfig(kidnapping_incident_cooldown_sec=60.0)
    worker = MonitoringWorker(
        config=cfg,
        event_bus=bus,
        incident_manager=inc_mgr,
        session_repo=ses_repo,
        evidence_store=store,
        evidence_repo=ev_repo,
        location_service=loc,
    )

    raw_frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    t1 = PersonTrack("TRACK_001", 1, "CAM_01", (0.2, 0.2, 0.5, 0.8), (0.35, 0.5), 0.9, TrackVisibilityState.OBSERVED, 1.0)
    som_frame = render_set_of_mark(raw_frame, [t1])

    from app.ai.vlm_verifier import VLMVerificationResult

    res1 = VLMVerificationResult(
        camera_id="CAM_01",
        track_id="TRACK_001",
        affected_track_id="TRACK_001",
        hands_tied_or_bound=True,
        face_covered_or_gagged=True,
        kidnapping_or_coercion_detected=True,
        bystander_actions=[],
        confidence=0.92,
        severity="CRITICAL",
        scene_summary="Verified [TRACK_001] bound wrists.",
        som_frame_bgr=som_frame,
        raw_trigger_frame_bgr=raw_frame,
        pre_event_frames_bgr=[raw_frame, raw_frame],
    )

    inc1 = worker.handle_vlm_verification(res1)
    assert inc1 is not None
    assert inc1.status == IncidentStatus.ACKNOWLEDGED.value
    assert inc1.metadata["acknowledged_by"] == "AI_AUTO_VERIFIER"
    assert inc1.metadata["auto_acknowledged"] is True
    assert inc1.metadata["location_status"] == "unavailable"
    assert inc1.metadata["gps"] is None
    assert inc1.metadata["timestamp_utc"].endswith("Z")
    assert isinstance(inc1.metadata["unix_epoch_ms"], int)

    # Verify original/ SHA-256 is intact AFTER auto-ack + _som.jpg + _ack.jpg writes
    ev_records = ev_repo.list_records()
    assert len(ev_records) == 1
    ev = ev_records[0]
    assert compute_sha256(Path(ev.image_path)) == ev.sha256  # VERIFIED

    manifest = json.loads(Path(ev.manifest_path).read_text(encoding="utf-8"))
    assert manifest["auto_acknowledged"] is True
    assert manifest["location_status"] == "unavailable"
    assert "som_snapshot" in manifest and (Path(ev.manifest_path).parent / manifest["som_snapshot"]).exists()
    assert "acknowledgment_snapshot" in manifest and (Path(ev.manifest_path).parent / manifest["acknowledgment_snapshot"]).exists()

    # Cooldown deduplication: repeated trigger within 60s must NOT create duplicate SQLite incident
    inc2 = worker.handle_vlm_verification(res1)
    assert inc2 is None
    assert len(inc_repo.list_incidents()) == 1
