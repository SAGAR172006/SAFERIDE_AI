"""Validated JSON configuration manager for SafeRide AI."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from app.core.types import RecognitionEngineMode

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "configs" / "default_config.json"
USER_CONFIG_FILE = PROJECT_ROOT / "configs" / "user_config.json"

VALID_RESOLUTIONS = {(640, 480), (1280, 720), (1920, 1080)}
VALID_FPS = {15, 30, 60}


@dataclass
class AppConfig:
    camera_index: int = 0
    resolution_width: int = 640
    resolution_height: int = 480
    target_fps: int = 30
    mirror_preview: bool = True
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.7
    min_hand_presence_confidence: float = 0.65
    min_tracking_confidence: float = 0.7
    gesture_sequence_window_sec: float = 3.0
    min_stage_stability_sec: float = 0.12
    max_tracking_interruption_sec: float = 0.35
    duplicate_alert_cooldown_sec: float = 15.0
    active_engine: str = RecognitionEngineMode.RULE_BASED.value
    show_landmarks: bool = True
    alert_sound_enabled: bool = False
    raw_video_recording_enabled: bool = False
    data_retention_days: int = 90
    selected_model_path: str = ""
    trained_model_confidence_threshold: float = 0.85
    mediapipe_model_path: str = "models/pretrained/hand_landmarker.task"
    # Phase 2A Multi-Person & Multi-Camera Settings
    multi_person_enabled: bool = True
    max_people_per_camera: int = 5
    tracker_algorithm: str = "ByteTrack"
    yolo_model_path: str = "models/pretrained/yolo11n.pt"
    yolo_imgsz: int = 416
    person_conf_threshold: float = 0.30
    pose_backend: str = "rtmw_wholebody"
    show_person_boxes: bool = True
    show_pose_skeleton: bool = True
    additional_camera_indices: List[int] = field(default_factory=list)
    # Evidence, 2s Continuous Incoming Capture & Optional Gemini Assist
    continuous_training_capture_enabled: bool = True
    continuous_capture_interval_sec: float = 2.0
    max_incoming_training_images: int = 500
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_auto_context_on_incident: bool = False
    # Option A & Phase 2B Whole-Body / Restraint / VLM Auto-Ack
    face_distress_enabled: bool = True
    face_covered_duration_sec: float = 2.0
    restraint_duration_sec: float = 2.5
    kidnapping_incident_cooldown_sec: float = 60.0
    location: Dict[str, Any] = field(
        default_factory=lambda: {
            "fixed_override_enabled": False,
            "fixed_lat": None,
            "fixed_lon": None,
        }
    )
    vlm: Dict[str, Any] = field(
        default_factory=lambda: {
            "enabled": True,
            "profile": "auto",
            "timeout_sec": 15.0,
            "dispatch_cooldown_sec": 12.0,
            "fallback_duration_sec": 4.0,
        }
    )

    def validate(self) -> None:
        if self.camera_index < 0:
            raise ValueError("camera_index must be >= 0")
        if (self.resolution_width, self.resolution_height) not in VALID_RESOLUTIONS:
            raise ValueError(f"Unsupported resolution: {self.resolution_width}x{self.resolution_height}")
        if self.target_fps not in VALID_FPS:
            raise ValueError(f"target_fps must be one of {sorted(VALID_FPS)}")
        if not 1 <= self.max_num_hands <= 4:
            raise ValueError("max_num_hands must be between 1 and 4")
        for attr in (
            "min_hand_detection_confidence",
            "min_hand_presence_confidence",
            "min_tracking_confidence",
            "trained_model_confidence_threshold",
        ):
            val = getattr(self, attr)
            if not 0.1 <= float(val) <= 0.99:
                raise ValueError(f"{attr} must be between 0.10 and 0.99")
        if not 1.0 <= self.gesture_sequence_window_sec <= 10.0:
            raise ValueError("gesture_sequence_window_sec must be between 1.0 and 10.0 seconds")
        if not 0.0 <= self.min_stage_stability_sec <= 1.0:
            raise ValueError("min_stage_stability_sec must be between 0.0 and 1.0 seconds")
        if not 0.0 <= self.max_tracking_interruption_sec <= 2.0:
            raise ValueError("max_tracking_interruption_sec must be between 0.0 and 2.0 seconds")
        if not 1.0 <= self.duplicate_alert_cooldown_sec <= 120.0:
            raise ValueError("duplicate_alert_cooldown_sec must be between 1.0 and 120.0 seconds")
        if self.active_engine not in {m.value for m in RecognitionEngineMode}:
            raise ValueError(f"Invalid active_engine: {self.active_engine}")
        if not 1 <= self.data_retention_days <= 3650:
            raise ValueError("data_retention_days must be between 1 and 3650")
        if not 1 <= self.max_people_per_camera <= 10:
            raise ValueError("max_people_per_camera must be between 1 and 10")
        if self.tracker_algorithm not in {"ByteTrack", "BoT-SORT"}:
            raise ValueError(f"Unsupported tracker_algorithm: {self.tracker_algorithm}")
        if self.pose_backend not in {"disabled", "rtmpose", "yolo_pose", "rtmw_wholebody"}:
            raise ValueError(f"Unsupported pose_backend: {self.pose_backend}")
        if self.yolo_imgsz not in {320, 416, 480, 640}:
            raise ValueError(f"Unsupported yolo_imgsz: {self.yolo_imgsz}")
        if not 0.5 <= self.continuous_capture_interval_sec <= 60.0:
            raise ValueError("continuous_capture_interval_sec must be between 0.5 and 60.0")
        if not 10 <= self.max_incoming_training_images <= 10000:
            raise ValueError("max_incoming_training_images must be between 10 and 10000")

    def resolve_mediapipe_model(self) -> Path:
        p = Path(self.mediapipe_model_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def resolve_yolo_model(self) -> Path:
        p = Path(self.yolo_model_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def resolve_selected_model(self) -> Path | None:
        if not self.selected_model_path.strip():
            return None
        p = Path(self.selected_model_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConfigManager:
    """Loads, validates, persists, and resets SafeRide AI configuration."""

    def __init__(
        self,
        user_config_path: Path = USER_CONFIG_FILE,
        default_config_path: Path = DEFAULT_CONFIG_FILE,
    ) -> None:
        self.user_config_path = Path(user_config_path)
        self.default_config_path = Path(default_config_path)
        self._config = self.load()

    @property
    def config(self) -> AppConfig:
        return self._config

    def load_defaults(self) -> AppConfig:
        if self.default_config_path.exists():
            raw = json.loads(self.default_config_path.read_text(encoding="utf-8"))
            cfg = AppConfig(**{k: v for k, v in raw.items() if hasattr(AppConfig, k)})
        else:
            cfg = AppConfig()
        cfg.validate()
        return cfg

    def load(self) -> AppConfig:
        base = self.load_defaults()
        if not self.user_config_path.exists():
            return base
        try:
            raw = json.loads(self.user_config_path.read_text(encoding="utf-8"))
            merged = base.to_dict()
            for k, v in raw.items():
                if k in merged:
                    merged[k] = v
            cfg = AppConfig(**merged)
            cfg.validate()
            return cfg
        except Exception as exc:
            logger.warning("Invalid user config (%s); falling back to defaults.", exc)
            return base

    def save(self, cfg: AppConfig) -> AppConfig:
        cfg.validate()
        self.user_config_path.parent.mkdir(parents=True, exist_ok=True)
        self.user_config_path.write_text(
            json.dumps(cfg.to_dict(), indent=2),
            encoding="utf-8",
        )
        self._config = cfg
        return cfg

    def restore_defaults(self) -> AppConfig:
        cfg = self.load_defaults()
        return self.save(cfg)
