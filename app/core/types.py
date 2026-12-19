"""Shared typed data structures for decoupled AI, Incident, DB, and UI communication."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class RecognitionEngineMode(str, Enum):
    RULE_BASED = "rule_based"
    TRAINED_MODEL = "trained_model"
    HYBRID = "hybrid"


class GestureClassification(str, Enum):
    EMERGENCY = "Emergency"
    NORMAL = "Normal"
    UNCONFIRMED = "Unconfirmed"
    EXPERIMENTAL_CUE = "Experimental suspicious cue"
    MONITORING = "Monitoring"
    UNKNOWN = "Unknown"


class FSMState(str, Enum):
    IDLE = "IDLE"
    PALM_DETECTED = "PALM_DETECTED"
    THUMB_TUCKED = "THUMB_TUCKED"
    FINGERS_CLOSED = "FINGERS_CLOSED"
    EMERGENCY_CONFIRMED = "EMERGENCY_CONFIRMED"
    COOLDOWN = "COOLDOWN"


class CameraHealthStatus(str, Enum):
    STOPPED = "Stopped"
    STARTING = "Starting"
    HEALTHY = "Healthy"
    PAUSED = "Paused"
    DEGRADED = "Degraded"
    DISCONNECTED = "Disconnected"
    ERROR = "Error"


class TrackVisibilityState(str, Enum):
    OBSERVED = "Observed"
    PREDICTED = "Predicted"
    LOST = "Lost"


@dataclass(slots=True)
class CameraDeviceInfo:
    index: int
    name: str
    backend: str
    supported_resolutions: List[Tuple[int, int]] = field(default_factory=list)


@dataclass(slots=True)
class FramePacket:
    frame_bgr: np.ndarray
    timestamp: float  # monotonic seconds
    wall_time: datetime
    frame_index: int
    width: int
    height: int


@dataclass(slots=True)
class RawHandDetection:
    landmarks_norm: np.ndarray  # shape (21, 3) normalized image coords
    world_landmarks: np.ndarray  # shape (21, 3) metric coords
    handedness: str  # "Left" | "Right"
    handedness_score: float
    presence_score: float
    bbox_norm: Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    quality_score: float


@dataclass(slots=True)
class TrackedHand:
    hand_id: int
    detection: RawHandDetection
    frames_missing: int = 0
    last_seen_ts: float = 0.0


@dataclass(slots=True)
class HandFeatures:
    hand_id: int
    handedness: str
    normalized_coords: np.ndarray  # (21, 3) canonical right-hand palm-normalized coords
    joint_angles_deg: np.ndarray  # (15,) flexion angles
    thumb_tuck_ratio: float
    finger_extension_ratios: np.ndarray  # (5,) thumb..pinky tip-to-wrist / palm_scale
    palm_facing_score: float  # > 0 means palm facing camera
    palm_scale: float
    wrist_velocity: float
    waving_score: float
    quality_score: float

    def to_feature_vector(self) -> np.ndarray:
        """Flatten into an 86-dim deterministic feature vector for ML models."""
        return np.concatenate([
            self.normalized_coords.reshape(-1),  # 63
            self.joint_angles_deg / 180.0,       # 15
            self.finger_extension_ratios,        # 5
            np.array(
                [self.thumb_tuck_ratio, self.palm_facing_score, self.wrist_velocity],
                dtype=np.float32,
            ),                                   # 3
        ]).astype(np.float32)


@dataclass(slots=True)
class HandGestureStateSnapshot:
    hand_id: int
    handedness: str
    fsm_state: FSMState
    gesture_name: str
    classification: GestureClassification
    stage_progress: int  # 0..3
    rule_agreement: str
    model_class: Optional[str] = None
    model_probability: Optional[float] = None
    waving_cue: bool = False
    emergency_triggered: bool = False
    stage_timestamps: Dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class PersonDetection:
    bbox_xyxy: Tuple[float, float, float, float]  # normalized [0, 1]
    confidence: float
    timestamp: float
    camera_id: str = "CAM_01"


@dataclass(slots=True)
class PoseObservation:
    keypoints_xy: np.ndarray       # shape (17, 2) normalized [0, 1]
    keypoint_scores: np.ndarray    # shape (17,)
    backend: str
    confidence: float
    wholebody_xy: Optional[np.ndarray] = None       # shape (133, 2) normalized [0, 1]
    wholebody_scores: Optional[np.ndarray] = None   # shape (133,)
    face_binding_status: str = "unverified"         # "verified" | "unverified_or_occluded"
    left_hand_tethered: bool = True
    right_hand_tethered: bool = True


@dataclass(slots=True)
class FaceDistressSnapshot:
    track_id: str
    dominant_emotion: str = "Neutral"
    emotion_probs: Dict[str, float] = field(default_factory=dict)
    distress_score: float = 0.0
    face_covered_candidate: bool = False
    face_covered_reason: str = "none"  # "none" | "full_face_occluded" | "possible_back_turned"
    face_covered_duration_sec: float = 0.0
    face_binding_status: str = "unverified"
    face_keypoint_conf: float = 0.0


@dataclass(slots=True)
class RestraintSnapshot:
    track_id: str
    hands_bound_candidate: bool = False
    restraint_mode: str = "none"  # "none" | "front_or_side_bound" | "behind_back_bound"
    restraint_duration_sec: float = 0.0
    inter_wrist_norm_dist: Optional[float] = None


@dataclass(slots=True)
class CoercionRelation:
    other_track_id: str
    norm_torso_distance: float
    approach_velocity: float
    relative_position: str
    facing_target: bool
    physical_intrusion: bool
    intrusion_duration_sec: float
    lockstep_dragging: bool
    dragging_duration_sec: float


@dataclass(slots=True)
class PersonTrack:
    track_id: str                  # temporary session ID e.g. TRACK_001
    numeric_id: int
    camera_id: str
    bbox_xyxy: Tuple[float, float, float, float]
    center_xy: Tuple[float, float]
    confidence: float
    visibility_state: TrackVisibilityState
    last_observed_ts: float
    frames_occluded: int = 0
    movement_history: List[Tuple[float, float, float]] = field(default_factory=list)
    pose: Optional[PoseObservation] = None
    hands: List[TrackedHand] = field(default_factory=list)
    hand_states: List[HandGestureStateSnapshot] = field(default_factory=list)
    face_distress: Optional[FaceDistressSnapshot] = None
    restraint: Optional[RestraintSnapshot] = None
    coercion_context: List[CoercionRelation] = field(default_factory=list)


@dataclass(slots=True)
class MonitoringSnapshot:
    frame_bgr: np.ndarray
    timestamp: float
    camera_health: CameraHealthStatus
    camera_fps: float
    inference_fps: float
    inference_latency_ms: float
    active_engine_label: str
    fallback_reason: Optional[str]
    detected_hands: List[TrackedHand]
    hand_states: List[HandGestureStateSnapshot]
    primary_gesture: str
    primary_classification: GestureClassification
    primary_stage_progress: int
    tracking_quality: float
    error_message: Optional[str] = None
    raw_metadata: Dict[str, Any] = field(default_factory=dict)
    camera_id: str = "CAM_01"
    person_tracks: List[PersonTrack] = field(default_factory=list)
    tracker_name: str = "ByteTrack"
    pose_backend: str = "Disabled"
    person_detector_ms: float = 0.0
    pose_ms: float = 0.0
    hand_ms: float = 0.0
    surroundings_snapshot: Dict[str, Any] = field(default_factory=dict)
    vlm_status: str = "Idle"


@dataclass(slots=True)
class PerformanceSnapshot:
    cpu_percent: float
    ram_mb: float
    ram_percent: float
    gpu_name: str
    gpu_util_percent: Optional[float]
    gpu_mem_mb: Optional[float]
    camera_fps: float
    inference_fps: float
    avg_latency_ms: float
