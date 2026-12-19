"""QThread multi-USB camera capture, YOLO person detection, ByteTrack/BoT-SORT tracking, and hand/pose AI."""

from __future__ import annotations

import collections
import logging
import threading
import time
import uuid
from datetime import datetime
from typing import Deque, Dict, List, Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.ai.hand_tracker import HandLandmarkerModelError, HandTracker
from app.ai.state_machine import StateMachineConfig
from app.ai.vlm_verifier import AsyncVLMVerifier, VLMVerificationResult
from app.camera.camera_manager import CameraManager, CameraProfile
from app.core.config import AppConfig
from app.core.event_bus import EventBus
from app.core.performance import PerformanceMonitor
from app.core.types import (
    CameraHealthStatus,
    GestureClassification,
    MonitoringSnapshot,
    RecognitionEngineMode,
)
from app.database.repositories import EvidenceRecord, EvidenceRepository, SessionRepository
from app.evidence.storage import LocalEvidenceStore
from app.incidents.manager import IncidentManager
from app.incidents.schemas import Incident
from app.location.gps_provider import LocationService
from app.vision.face_distress import FaceDistressAnalyzer
from app.vision.multi_person_tracker import TrackerAlgorithm
from app.vision.person_detector import PersonDetector, PersonDetectorError
from app.vision.person_pipeline import MultiPersonVisionPipeline
from app.vision.pose_estimator import PoseBackend, PoseEstimator
from app.vision.surroundings_analyzer import SurroundingsAnalyzer

logger = logging.getLogger(__name__)


class MonitoringWorker(QThread):
    """Non-blocking background multi-camera & multi-person AI loop decoupled from PySide6 UI."""

    recording_finished = Signal(object)  # dict payload or None
    recording_tick = Signal(float, int)  # elapsed_sec, captured_frames

    def __init__(
        self,
        config: AppConfig,
        event_bus: EventBus,
        incident_manager: IncidentManager,
        session_repo: SessionRepository,
        evidence_store: Optional[LocalEvidenceStore] = None,
        evidence_repo: Optional[EvidenceRepository] = None,
        location_service: Optional[LocationService] = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._event_bus = event_bus
        self._incident_manager = incident_manager
        self._session_repo = session_repo
        self._evidence_store = evidence_store or LocalEvidenceStore(
            max_incoming_images=config.max_incoming_training_images
        )
        self._evidence_repo = evidence_repo
        self._location_service = location_service or LocationService()

        self._camera_manager = CameraManager()
        self._perf = PerformanceMonitor(window=60)
        self._stop_event = threading.Event()
        self._paused = False
        self._config_lock = threading.Lock()
        self._pending_reconfig = False
        self._last_2s_capture_ts: Dict[str, float] = {}
        self._latest_frames_lock = threading.Lock()
        self._latest_frames_by_cam: Dict[str, np.ndarray] = {}

        # Sample recording buffer (uses primary camera CAM_01)
        self._rec_lock = threading.Lock()
        self._rec_active = False
        self._rec_raw_video = False
        self._rec_start_ts = 0.0
        self._rec_duration_sec = 3.0
        self._rec_features: List[np.ndarray] = []
        self._rec_landmarks: List[np.ndarray] = []
        self._rec_timestamps: List[float] = []
        self._rec_frames: List[np.ndarray] = []
        self._rec_handedness = "Right"

    @property
    def is_monitoring_active(self) -> bool:
        return self.isRunning() and not self._paused

    @property
    def camera_manager(self) -> CameraManager:
        return self._camera_manager

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if paused:
            self._camera_manager.pause_all()
        else:
            self._camera_manager.resume_all()

    def set_mirror(self, mirror: bool) -> None:
        with self._config_lock:
            self._config.mirror_preview = mirror
        self._camera_manager.set_mirror_all(mirror)

    def set_show_landmarks(self, show: bool) -> None:
        with self._config_lock:
            self._config.show_landmarks = show

    def _build_camera_profiles(self, cfg: AppConfig) -> List[CameraProfile]:
        indices = [cfg.camera_index] + [
            int(idx) for idx in cfg.additional_camera_indices if int(idx) != cfg.camera_index
        ]
        profiles: List[CameraProfile] = []
        for idx in indices:
            profiles.append(
                CameraProfile(
                    camera_id=CameraManager.make_camera_id(idx),
                    device_index=idx,
                    label=f"USB Camera {idx}",
                    width=cfg.resolution_width,
                    height=cfg.resolution_height,
                    target_fps=cfg.target_fps,
                    mirror=cfg.mirror_preview,
                    enabled=True,
                )
            )
        return profiles

    def capture_evidence_for_incident(self, incident: Incident, camera_id: Optional[str] = None) -> None:
        """Save latest cached frame into SafeRide_Data/Evidence/ and SQLite (e.g. for Manual SOS)."""
        with self._latest_frames_lock:
            if camera_id and camera_id in self._latest_frames_by_cam:
                cid = camera_id
                frame = self._latest_frames_by_cam[cid].copy()
            elif self._latest_frames_by_cam:
                cid, frm = next(iter(self._latest_frames_by_cam.items()))
                frame = frm.copy()
            else:
                return
        self._save_incident_evidence_sync(incident, frame, cid)

    def get_latest_frame_copy(self, camera_id: Optional[str] = None) -> tuple[Optional[str], Optional[np.ndarray]]:
        with self._latest_frames_lock:
            if camera_id and camera_id in self._latest_frames_by_cam:
                return camera_id, self._latest_frames_by_cam[camera_id].copy()
            if self._latest_frames_by_cam:
                cid, frm = next(iter(self._latest_frames_by_cam.items()))
                return cid, frm.copy()
        return None, None

    def _save_incident_evidence_sync(self, incident: Incident, frame_bgr: np.ndarray, camera_id: str) -> None:
        try:
            fix = self._location_service.get_current_location()
            loc_dict = fix.to_dict() if fix else None
            ev_res = self._evidence_store.save_incident_evidence(
                incident=incident,
                frame_bgr=frame_bgr,
                camera_id=camera_id,
                location=loc_dict,
            )
            if self._evidence_repo is not None:
                rec = EvidenceRecord(
                    evidence_id=ev_res.evidence_id,
                    incident_id=ev_res.incident_id,
                    camera_id=ev_res.camera_id,
                    timestamp=ev_res.timestamp,
                    detected_gesture=incident.detected_gesture,
                    status=incident.status,
                    image_path=str(ev_res.image_path),
                    manifest_path=str(ev_res.manifest_path),
                    sha256=ev_res.sha256,
                    latitude=fix.latitude if fix else None,
                    longitude=fix.longitude if fix else None,
                    location_accuracy_m=fix.accuracy_m if fix else None,
                    location_source=fix.source if fix else None,
                    acknowledged_at=incident.acknowledged_at,
                )
                self._evidence_repo.create(rec)
                self._event_bus.evidence_created.emit(rec)
        except Exception as exc:
            logger.exception("Failed to save incident evidence for %s: %s", incident.incident_id, exc)

    def handle_vlm_verification(self, result: VLMVerificationResult) -> Optional[Incident]:
        """Handle confirmed kidnapping/restraint verification (VLM or >=4s fallback) non-blockingly."""
        if not result.kidnapping_or_coercion_detected:
            return None
        with self._config_lock:
            cfg = self._config
        fix = self._location_service.get_current_location()
        loc_dict = fix.to_dict() if fix else None
        location_status = "available" if fix is not None else "unavailable"

        inc = self._incident_manager.trigger_restraint_auto_ack_incident(
            camera_id=result.camera_id,
            track_id=result.affected_track_id,
            vlm_verification=result.to_manifest_dict(),
            location_dict=loc_dict,
            location_status=location_status,
            cooldown_sec=cfg.kidnapping_incident_cooldown_sec,
        )
        if inc is None:
            return None

        self._save_incident_evidence_sync(inc, result.raw_trigger_frame_bgr, result.camera_id)
        self._evidence_store.record_acknowledgment(
            incident_id=inc.incident_id,
            acknowledged_at=inc.acknowledged_at or inc.timestamp,
            ack_location=loc_dict,
            ack_frame_bgr=result.raw_trigger_frame_bgr,
            camera_id=result.camera_id,
            som_frame_bgr=result.som_frame_bgr,
            pre_event_frames_bgr=result.pre_event_frames_bgr,
            extra_manifest_fields={
                "acknowledged_by": inc.metadata.get("acknowledged_by", "AI_AUTO_VERIFIER"),
                "auto_acknowledged": True,
                "timestamp_utc": inc.metadata.get("timestamp_utc"),
                "timestamp_local": inc.metadata.get("timestamp_local"),
                "unix_epoch_ms": inc.metadata.get("unix_epoch_ms"),
                "location_status": location_status,
                "vlm_verification": result.to_manifest_dict(),
            },
        )
        if self._evidence_repo is not None:
            self._evidence_repo.update_acknowledgment(
                incident_id=inc.incident_id,
                acknowledged_at=inc.acknowledged_at or inc.timestamp,
                status=inc.status,
            )
        return inc

    def apply_config(self, new_cfg: AppConfig) -> None:
        with self._config_lock:
            restart_cam = (
                new_cfg.camera_index != self._config.camera_index
                or new_cfg.additional_camera_indices != self._config.additional_camera_indices
                or new_cfg.resolution_width != self._config.resolution_width
                or new_cfg.resolution_height != self._config.resolution_height
                or new_cfg.target_fps != self._config.target_fps
            )
            self._config = new_cfg
            self._pending_reconfig = True
        self._camera_manager.set_mirror_all(new_cfg.mirror_preview)
        self._incident_manager.configure(
            cooldown_sec=new_cfg.duplicate_alert_cooldown_sec,
            sound_enabled=new_cfg.alert_sound_enabled,
            restraint_cooldown_sec=new_cfg.kidnapping_incident_cooldown_sec,
        )
        loc_cfg = new_cfg.location or {}
        self._location_service.configure_static_override(
            enabled=bool(loc_cfg.get("fixed_override_enabled", False)),
            lat=loc_cfg.get("fixed_lat"),
            lon=loc_cfg.get("fixed_lon"),
        )
        if restart_cam and self.isRunning():
            self._camera_manager.stop_all()
            self._camera_manager.configure_cameras(self._build_camera_profiles(new_cfg))
            self._camera_manager.start_all()

    def start_recording(self, duration_sec: float, record_raw_video: bool) -> None:
        with self._rec_lock:
            self._rec_active = True
            self._rec_raw_video = record_raw_video
            self._rec_start_ts = time.monotonic()
            self._rec_duration_sec = max(1.0, float(duration_sec))
            self._rec_features.clear()
            self._rec_landmarks.clear()
            self._rec_timestamps.clear()
            self._rec_frames.clear()
            self._rec_handedness = "Right"

    def stop_recording(self) -> None:
        self._finalize_recording(cancelled=False)

    def cancel_recording(self) -> None:
        self._finalize_recording(cancelled=True)

    def _finalize_recording(self, cancelled: bool) -> None:
        with self._rec_lock:
            if not self._rec_active:
                return
            self._rec_active = False
            if cancelled or len(self._rec_features) < 5:
                payload = {
                    "cancelled": cancelled,
                    "error": None if cancelled else "Too few frames with detected hands (< 5).",
                    "frame_count": len(self._rec_features),
                }
            else:
                primary_cam = CameraManager.make_camera_id(self._config.camera_index)
                payload = {
                    "cancelled": False,
                    "error": None,
                    "features": np.stack(self._rec_features, axis=0).astype(np.float32),
                    "landmarks": np.stack(self._rec_landmarks, axis=0).astype(np.float32),
                    "timestamps": np.asarray(self._rec_timestamps, dtype=np.float64),
                    "handedness": self._rec_handedness,
                    "fps": max(10.0, float(self._camera_manager.get_measured_fps(primary_cam) or self._config.target_fps)),
                    "frames_bgr": list(self._rec_frames) if self._rec_raw_video else None,
                    "frame_count": len(self._rec_features),
                }
            self._rec_features.clear()
            self._rec_landmarks.clear()
            self._rec_timestamps.clear()
            self._rec_frames.clear()
        self.recording_finished.emit(payload)

    def stop(self) -> None:
        self._stop_event.set()
        self.cancel_recording()
        self._camera_manager.stop_all()
        self.wait(6000)

    def run(self) -> None:
        self._stop_event.clear()
        self._paused = False
        session_id = f"SES-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5].upper()}"
        session_start_iso = datetime.now().isoformat(timespec="seconds")
        session_start_mono = time.monotonic()

        with self._config_lock:
            cfg = self._config

        # Initialize MediaPipe HandTracker in IMAGE mode for independent per-person ROI evaluation
        try:
            hand_tracker = HandTracker(
                model_path=cfg.resolve_mediapipe_model(),
                max_num_hands=cfg.max_num_hands,
                min_hand_detection_confidence=cfg.min_hand_detection_confidence,
                min_hand_presence_confidence=cfg.min_hand_presence_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
                running_mode="IMAGE",
            )
        except HandLandmarkerModelError as exc:
            logger.error("HandTracker init error: %s", exc)
            self._event_bus.camera_error.emit(str(exc))
            return

        person_detector: Optional[PersonDetector] = None
        if cfg.multi_person_enabled:
            try:
                person_detector = PersonDetector(
                    model_path=cfg.resolve_yolo_model(),
                    conf_threshold=cfg.person_conf_threshold,
                    imgsz=cfg.yolo_imgsz,
                    device="auto",
                )
            except PersonDetectorError as exc:
                logger.warning("PersonDetector disabled due to load error: %s", exc)

        loc_cfg = cfg.location or {}
        self._location_service.configure_static_override(
            enabled=bool(loc_cfg.get("fixed_override_enabled", False)),
            lat=loc_cfg.get("fixed_lat"),
            lon=loc_cfg.get("fixed_lon"),
        )
        self._incident_manager.configure(
            cooldown_sec=cfg.duplicate_alert_cooldown_sec,
            sound_enabled=cfg.alert_sound_enabled,
            restraint_cooldown_sec=cfg.kidnapping_incident_cooldown_sec,
        )

        pose_estimator = PoseEstimator(
            backend=PoseBackend(cfg.pose_backend),
            device="auto",
        )
        face_analyzer = FaceDistressAnalyzer(
            enabled=cfg.face_distress_enabled,
            face_covered_duration_sec=cfg.face_covered_duration_sec,
        )
        surroundings_analyzer = SurroundingsAnalyzer(
            restraint_duration_sec=cfg.restraint_duration_sec,
        )
        vlm_cfg = cfg.vlm or {}
        vlm_verifier = AsyncVLMVerifier(
            enabled=bool(vlm_cfg.get("enabled", True)),
            profile=str(vlm_cfg.get("profile", "auto")),
            timeout_sec=float(vlm_cfg.get("timeout_sec", 15.0)),
            dispatch_cooldown_sec=float(vlm_cfg.get("dispatch_cooldown_sec", 12.0)),
            fallback_duration_sec=float(vlm_cfg.get("fallback_duration_sec", 4.0)),
            on_verified=self.handle_vlm_verification,
        )
        vlm_verifier.start()

        self._camera_manager.configure_cameras(self._build_camera_profiles(cfg))
        self._camera_manager.start_all()

        pipelines: Dict[str, MultiPersonVisionPipeline] = {}
        inf_timestamps: Dict[str, Deque[float]] = {}
        last_perf_emit = 0.0
        last_session_save = 0.0
        last_errors: Dict[str, str] = {}

        def _get_pipeline(cid: str, current_cfg: AppConfig) -> MultiPersonVisionPipeline:
            pl = pipelines.get(cid)
            if pl is None:
                pl = MultiPersonVisionPipeline(
                    camera_id=cid,
                    hand_tracker=hand_tracker,
                    person_detector=person_detector,
                    pose_estimator=pose_estimator,
                    tracker_algorithm=TrackerAlgorithm(current_cfg.tracker_algorithm),
                    max_people=current_cfg.max_people_per_camera,
                    recognition_mode=RecognitionEngineMode(current_cfg.active_engine),
                    fsm_config=StateMachineConfig(
                        gesture_sequence_window_sec=current_cfg.gesture_sequence_window_sec,
                        min_stage_stability_sec=current_cfg.min_stage_stability_sec,
                        max_tracking_interruption_sec=current_cfg.max_tracking_interruption_sec,
                        duplicate_alert_cooldown_sec=current_cfg.duplicate_alert_cooldown_sec,
                    ),
                    trained_model_path=current_cfg.resolve_selected_model(),
                    confidence_threshold=current_cfg.trained_model_confidence_threshold,
                    multi_person_enabled=current_cfg.multi_person_enabled,
                    face_distress_analyzer=face_analyzer,
                    surroundings_analyzer=surroundings_analyzer,
                )
                pipelines[cid] = pl
            return pl

        try:
            while not self._stop_event.is_set():
                with self._config_lock:
                    cfg = self._config
                    reconfig = self._pending_reconfig
                    self._pending_reconfig = False

                if reconfig:
                    if pose_estimator.backend.value != cfg.pose_backend:
                        pose_estimator = PoseEstimator(backend=PoseBackend(cfg.pose_backend), device="auto")
                    if cfg.multi_person_enabled and person_detector is None:
                        try:
                            person_detector = PersonDetector(
                                model_path=cfg.resolve_yolo_model(),
                                conf_threshold=cfg.person_conf_threshold,
                                imgsz=cfg.yolo_imgsz,
                            )
                        except PersonDetectorError as exc:
                            logger.warning("PersonDetector reload failed: %s", exc)
                    for pl in pipelines.values():
                        pl.person_detector = person_detector
                        pl.pose_estimator = pose_estimator
                        pl.configure(
                            tracker_algorithm=TrackerAlgorithm(cfg.tracker_algorithm),
                            max_people=cfg.max_people_per_camera,
                            recognition_mode=RecognitionEngineMode(cfg.active_engine),
                            fsm_config=StateMachineConfig(
                                gesture_sequence_window_sec=cfg.gesture_sequence_window_sec,
                                min_stage_stability_sec=cfg.min_stage_stability_sec,
                                max_tracking_interruption_sec=cfg.max_tracking_interruption_sec,
                                duplicate_alert_cooldown_sec=cfg.duplicate_alert_cooldown_sec,
                            ),
                            trained_model_path=cfg.resolve_selected_model(),
                            confidence_threshold=cfg.trained_model_confidence_threshold,
                            multi_person_enabled=cfg.multi_person_enabled,
                        )

                if self._paused:
                    self.msleep(30)
                    continue

                frames_map = self._camera_manager.get_latest_frames()
                processed_any = False

                for cid, packet in frames_map.items():
                    cam_health = self._camera_manager.get_health(cid)
                    cam_err = self._camera_manager.get_last_error(cid)
                    if cam_err and last_errors.get(cid) != cam_err:
                        last_errors[cid] = cam_err
                        self._event_bus.camera_error.emit(f"[{cid}] {cam_err}")

                    if packet is None:
                        if cam_health in (CameraHealthStatus.ERROR, CameraHealthStatus.DISCONNECTED):
                            blank = np.zeros((480, 640, 3), dtype=np.uint8)
                            snap = MonitoringSnapshot(
                                frame_bgr=blank,
                                timestamp=time.monotonic(),
                                camera_health=cam_health,
                                camera_fps=0.0,
                                inference_fps=0.0,
                                inference_latency_ms=0.0,
                                active_engine_label="Rule-Based (Engine A)",
                                fallback_reason=None,
                                detected_hands=[],
                                hand_states=[],
                                primary_gesture="Camera unavailable",
                                primary_classification=GestureClassification.MONITORING,
                                primary_stage_progress=0,
                                tracking_quality=0.0,
                                error_message=cam_err,
                                camera_id=cid,
                            )
                            self._event_bus.monitoring_snapshot.emit(snap)
                        continue

                    processed_any = True
                    with self._latest_frames_lock:
                        self._latest_frames_by_cam[cid] = packet.frame_bgr

                    # Continuous every-2s training image saving while camera is active and NOT paused
                    if cfg.continuous_training_capture_enabled and not self._paused:
                        last_2s = self._last_2s_capture_ts.get(cid, 0.0)
                        if (packet.timestamp - last_2s) >= cfg.continuous_capture_interval_sec:
                            self._last_2s_capture_ts[cid] = packet.timestamp
                            self._evidence_store.max_incoming_images = cfg.max_incoming_training_images
                            self._evidence_store.save_training_incoming_frame(
                                camera_id=cid,
                                frame_bgr=packet.frame_bgr,
                                captured_at=packet.wall_time,
                            )

                    pipeline = _get_pipeline(cid, cfg)
                    t_inf_start = time.perf_counter()
                    out = pipeline.process_frame(packet.frame_bgr, packet.timestamp)
                    latency_ms = (time.perf_counter() - t_inf_start) * 1000.0

                    # Capture into dataset sample recorder on primary camera if active
                    if cid == CameraManager.make_camera_id(cfg.camera_index):
                        self._maybe_append_recording(
                            packet.frame_bgr, out.all_hands, packet.timestamp, out.person_tracks
                        )

                    for track_id, hs in out.emergency_events:
                        inc = self._incident_manager.trigger_ai_incident(
                            detected_gesture=hs.gesture_name,
                            recognition_engine=out.active_engine_label,
                            hand_id=hs.hand_id,
                            metadata={
                                "camera_id": cid,
                                "track_id": track_id,
                                "handedness": hs.handedness,
                                "rule_agreement": hs.rule_agreement,
                                "stage_timestamps": hs.stage_timestamps,
                                "model_class": hs.model_class,
                                "model_probability": hs.model_probability,
                            },
                            monotonic_ts=packet.timestamp,
                        )
                        if inc is not None:
                            self._save_incident_evidence_sync(inc, packet.frame_bgr, cid)

                    vlm_verifier.evaluate_and_dispatch(
                        camera_id=cid,
                        frame_bgr=packet.frame_bgr,
                        tracks=out.person_tracks,
                        surroundings_snapshot=out.surroundings_snapshot or {},
                        ts=packet.timestamp,
                    )

                    now_mono = time.monotonic()
                    ts_q = inf_timestamps.setdefault(cid, collections.deque(maxlen=45))
                    ts_q.append(now_mono)
                    inf_fps = (
                        (len(ts_q) - 1) / (ts_q[-1] - ts_q[0])
                        if len(ts_q) >= 2 and (ts_q[-1] - ts_q[0]) > 0
                        else 0.0
                    )

                    cam_fps = self._camera_manager.get_measured_fps(cid)
                    self._perf.record_step(cam_fps, inf_fps, latency_ms)

                    avg_quality = (
                        float(np.mean([th.detection.quality_score for th in out.all_hands]))
                        if out.all_hands
                        else out.quality_report.quality_factor
                    )

                    snapshot = MonitoringSnapshot(
                        frame_bgr=packet.frame_bgr,
                        timestamp=packet.timestamp,
                        camera_health=cam_health,
                        camera_fps=cam_fps,
                        inference_fps=inf_fps,
                        inference_latency_ms=latency_ms,
                        active_engine_label=out.active_engine_label,
                        fallback_reason=out.fallback_reason,
                        detected_hands=out.all_hands,
                        hand_states=out.all_hand_states,
                        primary_gesture=out.primary_gesture,
                        primary_classification=out.primary_classification,
                        primary_stage_progress=out.primary_stage_progress,
                        tracking_quality=avg_quality,
                        error_message=cam_err,
                        camera_id=cid,
                        person_tracks=out.person_tracks,
                        tracker_name=cfg.tracker_algorithm if cfg.multi_person_enabled else "Off",
                        pose_backend=pose_estimator.active_label,
                        person_detector_ms=out.person_detector_ms,
                        pose_ms=out.pose_ms,
                        hand_ms=out.hand_ms,
                        surroundings_snapshot=out.surroundings_snapshot or {},
                        vlm_status=vlm_verifier.status,
                        raw_metadata={
                            "mean_luma": round(out.quality_report.mean_luma, 1),
                            "is_low_light": out.quality_report.is_low_light,
                            "is_blurry": out.quality_report.is_blurry,
                        },
                    )
                    self._event_bus.monitoring_snapshot.emit(snapshot)

                if not processed_any:
                    self.msleep(8)

                now_mono = time.monotonic()
                if now_mono - last_perf_emit >= 0.5:
                    last_perf_emit = now_mono
                    self._event_bus.performance_updated.emit(self._perf.snapshot())

                if now_mono - last_session_save >= 5.0:
                    last_session_save = now_mono
                    ps = self._perf.snapshot()
                    self._session_repo.upsert_session(
                        session_id=session_id,
                        started_at=session_start_iso,
                        ended_at=datetime.now().isoformat(timespec="seconds"),
                        duration_sec=now_mono - session_start_mono,
                        avg_camera_fps=ps.camera_fps,
                        avg_inference_fps=ps.inference_fps,
                        avg_latency_ms=ps.avg_latency_ms,
                    )
        finally:
            vlm_verifier.stop()
            self._camera_manager.stop_all()
            hand_tracker.close()
            ps = self._perf.snapshot()
            self._session_repo.upsert_session(
                session_id=session_id,
                started_at=session_start_iso,
                ended_at=datetime.now().isoformat(timespec="seconds"),
                duration_sec=time.monotonic() - session_start_mono,
                avg_camera_fps=ps.camera_fps,
                avg_inference_fps=ps.inference_fps,
                avg_latency_ms=ps.avg_latency_ms,
            )

    def _maybe_append_recording(self, frame_bgr, all_hands, timestamp: float, person_tracks) -> None:
        from app.ai.feature_extractor import FeatureExtractor

        should_finish = False
        elapsed = 0.0
        count = 0
        with self._rec_lock:
            if not self._rec_active:
                return
            elapsed = timestamp - self._rec_start_ts
            if all_hands:
                th = all_hands[0]
                if not hasattr(self, "_rec_feat_ext"):
                    self._rec_feat_ext = FeatureExtractor()
                hf = self._rec_feat_ext.extract(th.hand_id, th.detection, timestamp)
                self._rec_features.append(hf.to_feature_vector())
                self._rec_landmarks.append(th.detection.landmarks_norm)
                self._rec_timestamps.append(timestamp)
                self._rec_handedness = th.detection.handedness
            if self._rec_raw_video:
                self._rec_frames.append(cv2.resize(frame_bgr, (640, 360)))
            count = len(self._rec_features)
            if elapsed >= self._rec_duration_sec:
                should_finish = True

        self.recording_tick.emit(elapsed, count)
        if should_finish:
            self._finalize_recording(cancelled=False)
