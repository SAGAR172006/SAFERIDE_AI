"""Per-camera multi-person detection, tracking, pose estimation, and cropped hand gesture pipeline."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.ai.feature_extractor import FeatureExtractor
from app.ai.hand_tracker import HandTracker
from app.ai.hybrid_classifier import HybridGestureClassifier
from app.ai.identity_tracker import HandIdentityTracker
from app.ai.state_machine import StateMachineConfig
from app.core.types import (
    GestureClassification,
    HandGestureStateSnapshot,
    PersonTrack,
    RawHandDetection,
    RecognitionEngineMode,
    TrackedHand,
    TrackVisibilityState,
)
from app.vision.face_distress import FaceDistressAnalyzer
from app.vision.multi_person_tracker import MultiPersonTracker, TrackerAlgorithm
from app.vision.person_detector import PersonDetector
from app.vision.pose_estimator import PoseBackend, PoseEstimator, _bbox_iou, _shoulder_width, verify_anatomical_tethering
from app.vision.preprocessing import FramePreprocessor, FrameQualityReport
from app.vision.surroundings_analyzer import SurroundingsAnalyzer

logger = logging.getLogger(__name__)


@dataclass
class _PerPersonContext:
    id_tracker: HandIdentityTracker
    feat_extractor: FeatureExtractor
    classifier: HybridGestureClassifier


@dataclass
class PipelineStepOutput:
    camera_id: str
    quality_report: FrameQualityReport
    person_tracks: List[PersonTrack]
    all_hands: List[TrackedHand]
    all_hand_states: List[HandGestureStateSnapshot]
    emergency_events: List[Tuple[str, HandGestureStateSnapshot]]  # (track_id, snapshot)
    primary_gesture: str
    primary_classification: GestureClassification
    primary_stage_progress: int
    person_detector_ms: float
    pose_ms: float
    hand_ms: float
    active_engine_label: str
    fallback_reason: Optional[str]
    surroundings_snapshot: Dict[str, Any] = None  # type: ignore[assignment]


class MultiPersonVisionPipeline:
    """
    Phase 2A per-camera pipeline:
      raw frame -> quality preprocessing -> YOLO person detection -> ByteTrack/BoT-SORT (<=5 tracks)
      -> per-OBSERVED-person padded crop -> MediaPipe HandTracker + isolated GestureStateMachine
      -> optional RTMPose/YOLO-pose estimation.
    """

    def __init__(
        self,
        camera_id: str,
        hand_tracker: HandTracker,
        person_detector: Optional[PersonDetector] = None,
        pose_estimator: Optional[PoseEstimator] = None,
        tracker_algorithm: TrackerAlgorithm = TrackerAlgorithm.BYTETRACK,
        max_people: int = 5,
        recognition_mode: RecognitionEngineMode = RecognitionEngineMode.RULE_BASED,
        fsm_config: Optional[StateMachineConfig] = None,
        trained_model_path: Optional[Path] = None,
        confidence_threshold: float = 0.85,
        multi_person_enabled: bool = True,
        fallback_fullframe_when_empty: bool = True,
        face_distress_analyzer: Optional[FaceDistressAnalyzer] = None,
        surroundings_analyzer: Optional[SurroundingsAnalyzer] = None,
    ) -> None:
        self.camera_id = camera_id
        self.hand_tracker = hand_tracker
        self.person_detector = person_detector
        self.pose_estimator = pose_estimator
        self.multi_person_enabled = multi_person_enabled
        self.fallback_fullframe_when_empty = fallback_fullframe_when_empty

        self.recognition_mode = recognition_mode
        self.fsm_config = fsm_config or StateMachineConfig()
        self.trained_model_path = trained_model_path
        self.confidence_threshold = confidence_threshold

        self.preprocessor = FramePreprocessor()
        self.face_distress_analyzer = face_distress_analyzer or FaceDistressAnalyzer(load_onnx_model=False)
        self.surroundings_analyzer = surroundings_analyzer or SurroundingsAnalyzer()
        self.tracker = MultiPersonTracker(
            camera_id=camera_id,
            algorithm=tracker_algorithm,
            max_people=max_people,
        )
        self._person_contexts: Dict[str, _PerPersonContext] = {}

    def _get_or_create_context(self, track_id: str) -> _PerPersonContext:
        ctx = self._person_contexts.get(track_id)
        if ctx is None:
            ctx = _PerPersonContext(
                id_tracker=HandIdentityTracker(
                    max_interruption_sec=self.fsm_config.max_tracking_interruption_sec
                ),
                feat_extractor=FeatureExtractor(),
                classifier=HybridGestureClassifier(
                    mode=self.recognition_mode,
                    fsm_config=self.fsm_config,
                    model_path=self.trained_model_path,
                    confidence_threshold=self.confidence_threshold,
                ),
            )
            self._person_contexts[track_id] = ctx
        return ctx

    def configure(
        self,
        tracker_algorithm: TrackerAlgorithm,
        max_people: int,
        recognition_mode: RecognitionEngineMode,
        fsm_config: StateMachineConfig,
        trained_model_path: Optional[Path],
        confidence_threshold: float,
        multi_person_enabled: bool,
    ) -> None:
        self.tracker.set_algorithm(tracker_algorithm)
        self.tracker.max_people = max(1, int(max_people))
        self.recognition_mode = recognition_mode
        self.fsm_config = fsm_config
        self.trained_model_path = trained_model_path
        self.confidence_threshold = confidence_threshold
        self.multi_person_enabled = multi_person_enabled
        for ctx in self._person_contexts.values():
            ctx.id_tracker.max_interruption_sec = fsm_config.max_tracking_interruption_sec
            ctx.classifier.configure(
                mode=recognition_mode,
                fsm_config=fsm_config,
                model_path=trained_model_path,
                confidence_threshold=confidence_threshold,
            )

    @staticmethod
    def _extract_padded_crop(
        frame_bgr: np.ndarray,
        bbox_norm: Tuple[float, float, float, float],
        pad_ratio: float = 0.18,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_norm
        bw, bh = (x2 - x1), (y2 - y1)
        px1 = max(0.0, x1 - pad_ratio * bw)
        py1 = max(0.0, y1 - pad_ratio * bh)
        px2 = min(1.0, x2 + pad_ratio * bw)
        py2 = min(1.0, y2 + pad_ratio * bh)

        ix1, iy1 = max(0, int(px1 * w)), max(0, int(py1 * h))
        ix2, iy2 = min(w, int(px2 * w)), min(h, int(py2 * h))
        if ix2 <= ix1 + 8 or iy2 <= iy1 + 8:
            return np.empty((0, 0, 3), dtype=np.uint8), (px1, py1, px2, py2)
        return frame_bgr[iy1:iy2, ix1:ix2], (ix1 / w, iy1 / h, ix2 / w, iy2 / h)

    @staticmethod
    def _resize_for_hand_tracker(img_bgr: np.ndarray, max_dim: int = 720) -> np.ndarray:
        """Downscale 1080p+ crops before MediaPipe to preserve real-time FPS (normalized coords are invariant)."""
        h, w = img_bgr.shape[:2]
        longest = max(h, w)
        if longest <= max_dim:
            return img_bgr
        scale = max_dim / float(longest)
        return cv2.resize(
            img_bgr,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def _map_hand_to_full_frame(
        det: RawHandDetection,
        crop_box_norm: Tuple[float, float, float, float],
        quality_factor: float,
    ) -> RawHandDetection:
        cx1, cy1, cx2, cy2 = crop_box_norm
        cw = max(1e-5, cx2 - cx1)
        ch = max(1e-5, cy2 - cy1)

        full_lm = det.landmarks_norm.copy()
        full_lm[:, 0] = np.clip(cx1 + full_lm[:, 0] * cw, 0.0, 1.0)
        full_lm[:, 1] = np.clip(cy1 + full_lm[:, 1] * ch, 0.0, 1.0)

        bx1, by1, bx2, by2 = det.bbox_norm
        full_bbox = (
            float(np.clip(cx1 + bx1 * cw, 0.0, 1.0)),
            float(np.clip(cy1 + by1 * ch, 0.0, 1.0)),
            float(np.clip(cx1 + bx2 * cw, 0.0, 1.0)),
            float(np.clip(cy1 + by2 * ch, 0.0, 1.0)),
        )
        return RawHandDetection(
            landmarks_norm=full_lm,
            world_landmarks=det.world_landmarks,
            handedness=det.handedness,
            handedness_score=det.handedness_score,
            presence_score=det.presence_score,
            bbox_norm=full_bbox,
            quality_score=float(np.clip(det.quality_score * quality_factor, 0.0, 1.0)),
        )

    def process_frame(self, raw_bgr: np.ndarray, timestamp: float) -> PipelineStepOutput:
        proc_bgr, quality_rep = self.preprocessor.assess_and_prepare(raw_bgr)

        person_ms = 0.0
        pose_ms = 0.0
        hand_ms = 0.0

        active_tracks: List[PersonTrack] = []
        lost_tracks: List[PersonTrack] = []

        if self.multi_person_enabled and self.person_detector is not None:
            t_p0 = time.perf_counter()
            person_dets = self.person_detector.detect(proc_bgr, timestamp, self.camera_id)
            active_tracks, lost_tracks = self.tracker.update(person_dets, timestamp, frame_bgr=proc_bgr)
            person_ms = (time.perf_counter() - t_p0) * 1000.0

        # Prune lost person contexts to avoid memory growth
        for lt in lost_tracks:
            self._person_contexts.pop(lt.track_id, None)

        all_hands: List[TrackedHand] = []
        all_states: List[HandGestureStateSnapshot] = []
        emergency_events: List[Tuple[str, HandGestureStateSnapshot]] = []

        engine_label = "Rule-Based (Engine A)"
        fallback_reason: Optional[str] = None

        if active_tracks:
            observed_crops: Dict[str, Tuple[np.ndarray, Tuple[float, float, float, float]]] = {}
            for trk in active_tracks:
                # CRITICAL SAFETY RULE: Predicted tracks during occlusion MUST NOT run observation/emergency inference
                if trk.visibility_state != TrackVisibilityState.OBSERVED:
                    continue

                crop_bgr, crop_box = self._extract_padded_crop(proc_bgr, trk.bbox_xyxy, pad_ratio=0.18)
                if crop_bgr.size == 0:
                    continue
                observed_crops[trk.track_id] = (crop_bgr, crop_box)

                # Optional whole-body pose on person crop
                if self.pose_estimator is not None and self.pose_estimator.backend != PoseBackend.DISABLED:
                    t_pose0 = time.perf_counter()
                    trk.pose = self.pose_estimator.estimate_on_crop(crop_bgr, crop_box)
                    pose_ms += (time.perf_counter() - t_pose0) * 1000.0

            # Enforce strict anatomical tethering across overlapping OBSERVED tracks
            if self.pose_estimator is not None and self.pose_estimator.backend == PoseBackend.RTMW_WHOLEBODY:
                verify_anatomical_tethering(active_tracks, iou_threshold=0.15)

            for trk in active_tracks:
                if trk.visibility_state != TrackVisibilityState.OBSERVED:
                    continue
                crop_entry = observed_crops.get(trk.track_id)
                if crop_entry is None:
                    continue
                crop_bgr, crop_box = crop_entry

                # Cropped hand tracking + wrist-tether gate + isolated per-person gesture FSM
                t_h0 = time.perf_counter()
                hand_input_bgr = self._resize_for_hand_tracker(crop_bgr, max_dim=720)
                crop_dets = self.hand_tracker.detect(hand_input_bgr, timestamp)
                mapped_dets = [
                    self._map_hand_to_full_frame(d, crop_box, quality_rep.quality_factor)
                    for d in crop_dets
                ]
                if self.pose_estimator is not None and self.pose_estimator.backend == PoseBackend.RTMW_WHOLEBODY:
                    mapped_dets = self._filter_hands_by_wrist_tether(trk, mapped_dets, active_tracks)

                ctx = self._get_or_create_context(trk.track_id)
                tracked_hands = ctx.id_tracker.update(mapped_dets, timestamp)
                active_ids = set(ctx.id_tracker.active_track_ids)
                ctx.feat_extractor.prune_tracks(active_ids)
                ctx.classifier.prune_stale(active_ids, timestamp)

                feats = [ctx.feat_extractor.extract(th.hand_id, th.detection, timestamp) for th in tracked_hands]
                snaps, _, _, _ = ctx.classifier.evaluate(feats, timestamp)
                hand_ms += (time.perf_counter() - t_h0) * 1000.0

                engine_label = ctx.classifier.effective_mode_label
                if ctx.classifier.fallback_reason:
                    fallback_reason = ctx.classifier.fallback_reason

                trk.hands = tracked_hands
                trk.hand_states = snaps
                trk.face_distress = self.face_distress_analyzer.analyze_track(proc_bgr, trk, quality_rep, timestamp)
                all_hands.extend(tracked_hands)
                all_states.extend(snaps)
                for s in snaps:
                    if s.emergency_triggered:
                        emergency_events.append((trk.track_id, s))

        elif not self.multi_person_enabled or self.fallback_fullframe_when_empty:
            # Close-up webcam fallback when only a hand is visible and no full torso is detected
            t_h0 = time.perf_counter()
            hand_input_bgr = self._resize_for_hand_tracker(proc_bgr, max_dim=720)
            dets = self.hand_tracker.detect(hand_input_bgr, timestamp)
            ctx = self._get_or_create_context("TRACK_CLOSEUP")
            tracked_hands = ctx.id_tracker.update(dets, timestamp)
            active_ids = set(ctx.id_tracker.active_track_ids)
            ctx.feat_extractor.prune_tracks(active_ids)
            ctx.classifier.prune_stale(active_ids, timestamp)
            feats = [ctx.feat_extractor.extract(th.hand_id, th.detection, timestamp) for th in tracked_hands]
            snaps, _, _, _ = ctx.classifier.evaluate(feats, timestamp)
            hand_ms = (time.perf_counter() - t_h0) * 1000.0
            engine_label = ctx.classifier.effective_mode_label
            fallback_reason = ctx.classifier.fallback_reason
            all_hands.extend(tracked_hands)
            all_states.extend(snaps)
            for s in snaps:
                if s.emergency_triggered:
                    emergency_events.append(("TRACK_CLOSEUP", s))

        if all_states:
            priority = {
                GestureClassification.EMERGENCY: 5,
                GestureClassification.UNCONFIRMED: 4,
                GestureClassification.EXPERIMENTAL_CUE: 3,
                GestureClassification.NORMAL: 2,
                GestureClassification.UNKNOWN: 1,
                GestureClassification.MONITORING: 0,
            }
            primary = max(all_states, key=lambda s: (priority.get(s.classification, 0), s.stage_progress))
            primary_gesture = primary.gesture_name
            primary_cls = primary.classification
            primary_prog = primary.stage_progress
        else:
            primary_gesture = "Monitoring (No hand detected)" if active_tracks else "No person/hand detected"
            primary_cls = GestureClassification.MONITORING
            primary_prog = 0

        self.face_distress_analyzer.prune_stale({t.track_id for t in active_tracks})
        surroundings_snapshot = self.surroundings_analyzer.analyze(active_tracks, timestamp)

        return PipelineStepOutput(
            camera_id=self.camera_id,
            quality_report=quality_rep,
            person_tracks=active_tracks,
            all_hands=all_hands,
            all_hand_states=all_states,
            emergency_events=emergency_events,
            primary_gesture=primary_gesture,
            primary_classification=primary_cls,
            primary_stage_progress=primary_prog,
            person_detector_ms=person_ms,
            pose_ms=pose_ms,
            hand_ms=hand_ms,
            active_engine_label=engine_label,
            fallback_reason=fallback_reason,
            surroundings_snapshot=surroundings_snapshot,
        )

    @staticmethod
    def _filter_hands_by_wrist_tether(
        trk: PersonTrack,
        dets: List[RawHandDetection],
        all_tracks: List[PersonTrack],
    ) -> List[RawHandDetection]:
        """When RTMW wholebody is active and multiple tracks overlap, discard MediaPipe hands not tethered to trk."""
        if not dets or trk.pose is None:
            return dets
        overlapping = [
            other for other in all_tracks
            if other.track_id != trk.track_id
            and other.visibility_state == TrackVisibilityState.OBSERVED
            and _bbox_iou(trk.bbox_xyxy, other.bbox_xyxy) > 0.15
        ]
        if not overlapping:
            return dets

        sw = _shoulder_width(trk.pose, trk.bbox_xyxy)
        self_wrists: List[np.ndarray] = []
        if trk.pose.left_hand_tethered and trk.pose.keypoint_scores[9] >= 0.15:
            self_wrists.append(trk.pose.keypoints_xy[9])
        if trk.pose.right_hand_tethered and trk.pose.keypoint_scores[10] >= 0.15:
            self_wrists.append(trk.pose.keypoints_xy[10])
        if not self_wrists:
            return dets

        other_wrists: List[np.ndarray] = []
        for o in overlapping:
            if o.pose is not None:
                if o.pose.left_hand_tethered and o.pose.keypoint_scores[9] >= 0.15:
                    other_wrists.append(o.pose.keypoints_xy[9])
                if o.pose.right_hand_tethered and o.pose.keypoint_scores[10] >= 0.15:
                    other_wrists.append(o.pose.keypoints_xy[10])

        kept: List[RawHandDetection] = []
        for d in dets:
            w_xy = d.landmarks_norm[0, :2]
            d_self = min(float(np.hypot(w_xy[0] - sw_xy[0], w_xy[1] - sw_xy[1])) for sw_xy in self_wrists)
            d_other = (
                min(float(np.hypot(w_xy[0] - ow_xy[0], w_xy[1] - ow_xy[1])) for ow_xy in other_wrists)
                if other_wrists
                else 999.0
            )
            if d_self <= 0.45 * sw and d_self <= d_other * 1.05:
                kept.append(d)
        return kept
