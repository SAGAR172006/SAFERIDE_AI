"""Page 5: Settings — Monochrome Categorized Configuration, .env Gemini Integration & Privacy Controls."""

from __future__ import annotations

import os
from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.config import PROJECT_ROOT, AppConfig, ConfigManager
from app.core.env_loader import load_dotenv_file, save_env_key
from app.core.types import CameraDeviceInfo, RecognitionEngineMode
from app.database.repositories import IncidentRepository


class SettingsPage(QWidget):
    config_saved = Signal(object)  # AppConfig
    incidents_purged = Signal()

    def __init__(
        self,
        config_manager: ConfigManager,
        incident_repo: IncidentRepository,
    ) -> None:
        super().__init__()
        self.config_manager = config_manager
        self.incident_repo = incident_repo
        self._build_ui()
        self.load_from_config(self.config_manager.config)

    def _make_section_card(self, title_text: str) -> tuple[QFrame, QFormLayout]:
        card = QFrame()
        card.setObjectName("Card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 12, 16, 14)
        outer.setSpacing(10)

        hdr = QLabel(title_text)
        hdr.setObjectName("SectionTitle")
        outer.addWidget(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("background-color: #343638; max-height: 1px; border: none;")
        outer.addWidget(sep)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignTop)
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(9)
        outer.addLayout(form)
        return card, form

    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(16, 14, 16, 16)
        root.setSpacing(12)

        top_hdr = QLabel("SYSTEM & AI ENGINE CONFIGURATION")
        top_hdr.setObjectName("CardTitle")
        root.addWidget(top_hdr)

        # 1. Camera Configuration
        cam_card, cam_form = self._make_section_card("Camera Configuration")
        self.cam_combo = QComboBox()
        cam_form.addRow("Camera Device", self.cam_combo)

        self.res_combo = QComboBox()
        self.res_combo.addItem("640 × 480 (480p)", (640, 480))
        self.res_combo.addItem("1280 × 720 (720p)", (1280, 720))
        self.res_combo.addItem("1920 × 1080 (1080p)", (1920, 1080))
        cam_form.addRow("Camera Resolution", self.res_combo)

        self.fps_combo = QComboBox()
        self.fps_combo.addItem("15 FPS", 15)
        self.fps_combo.addItem("30 FPS (Default)", 30)
        self.fps_combo.addItem("60 FPS (Where hardware supports)", 60)
        cam_form.addRow("Target Capture FPS", self.fps_combo)

        self.extra_cams_input = QLineEdit()
        self.extra_cams_input.setPlaceholderText("Comma-separated extra USB indices, e.g. 1, 2")
        cam_form.addRow("Additional USB Camera Indices", self.extra_cams_input)
        root.addWidget(cam_card)

        # 2. Detection Configuration
        det_card, det_form = self._make_section_card("Detection Configuration")
        self.max_hands_spin = QSpinBox()
        self.max_hands_spin.setRange(1, 4)
        det_form.addRow("Maximum Detected Hands", self.max_hands_spin)

        self.det_conf_spin = QDoubleSpinBox()
        self.det_conf_spin.setRange(0.10, 0.99)
        self.det_conf_spin.setSingleStep(0.05)
        det_form.addRow("Hand Detection Confidence Threshold", self.det_conf_spin)

        self.trk_conf_spin = QDoubleSpinBox()
        self.trk_conf_spin.setRange(0.10, 0.99)
        self.trk_conf_spin.setSingleStep(0.05)
        det_form.addRow("Tracking Confidence Threshold", self.trk_conf_spin)
        root.addWidget(det_card)

        # 3. Gesture Recognition
        gest_card, gest_form = self._make_section_card("Gesture Recognition")
        self.seq_win_spin = QDoubleSpinBox()
        self.seq_win_spin.setRange(1.0, 10.0)
        self.seq_win_spin.setSingleStep(0.5)
        gest_form.addRow("Gesture Sequence Window (sec)", self.seq_win_spin)

        self.stab_spin = QDoubleSpinBox()
        self.stab_spin.setRange(0.0, 1.0)
        self.stab_spin.setSingleStep(0.02)
        gest_form.addRow("Minimum Stage Stability (sec)", self.stab_spin)

        self.interrupt_spin = QDoubleSpinBox()
        self.interrupt_spin.setRange(0.0, 2.0)
        self.interrupt_spin.setSingleStep(0.05)
        gest_form.addRow("Allowed Short Tracking Interruption (sec)", self.interrupt_spin)

        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(1.0, 120.0)
        self.cooldown_spin.setSingleStep(1.0)
        gest_form.addRow("Duplicate Alert Cooldown (sec)", self.cooldown_spin)
        root.addWidget(gest_card)

        # 4. AI Engine
        eng_card, eng_form = self._make_section_card("AI Engine")
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("Rule-Based (Engine A — Default)", RecognitionEngineMode.RULE_BASED.value)
        self.engine_combo.addItem("Trained Model (Engine B)", RecognitionEngineMode.TRAINED_MODEL.value)
        self.engine_combo.addItem("Hybrid (Trained Model + FSM Gate)", RecognitionEngineMode.HYBRID.value)
        eng_form.addRow("Active Recognition Engine", self.engine_combo)

        self.model_combo = QComboBox()
        eng_form.addRow("Selected Trained Model", self.model_combo)
        root.addWidget(eng_card)

        # 5. Multi-Person Tracking
        mp_card, mp_form = self._make_section_card("Multi-Person Tracking")
        self.multi_person_chk = QCheckBox("Enable YOLO Multi-Person Detection & Tracking")
        mp_form.addRow("Multi-Person Detection", self.multi_person_chk)

        self.max_people_spin = QSpinBox()
        self.max_people_spin.setRange(1, 10)
        mp_form.addRow("Maximum Tracked People per Camera", self.max_people_spin)

        self.tracker_algo_combo = QComboBox()
        self.tracker_algo_combo.addItems(["ByteTrack", "BoT-SORT"])
        mp_form.addRow("Multi-Object Tracker", self.tracker_algo_combo)

        self.yolo_imgsz_combo = QComboBox()
        for sz in (320, 416, 480, 640):
            self.yolo_imgsz_combo.addItem(f"{sz} px", sz)
        mp_form.addRow("YOLO Input Resolution", self.yolo_imgsz_combo)

        self.pose_backend_combo = QComboBox()
        self.pose_backend_combo.addItem("RTMW-m WholeBody 133-kpt (Option A)", "rtmw_wholebody")
        self.pose_backend_combo.addItem("Disabled (Fastest)", "disabled")
        self.pose_backend_combo.addItem("RTMPose (ONNX / rtmlib)", "rtmpose")
        self.pose_backend_combo.addItem("YOLO11n-Pose", "yolo_pose")
        mp_form.addRow("Whole-Body Pose Estimator", self.pose_backend_combo)
        root.addWidget(mp_card)

        # 6. Visualization, Alerts & Retention
        vis_card, vis_form = self._make_section_card("Visualization, Alerts & Retention")
        self.landmarks_chk = QCheckBox("Enable Hand Landmark Visualization")
        vis_form.addRow("Landmark Overlay", self.landmarks_chk)

        self.sound_chk = QCheckBox("Enable Local Audible Demonstration Alert")
        vis_form.addRow("Alert Sound", self.sound_chk)

        self.retention_spin = QSpinBox()
        self.retention_spin.setRange(1, 3650)
        vis_form.addRow("Incident Retention (days)", self.retention_spin)
        root.addWidget(vis_card)

        # 7. Evidence Capture & Gemini (.env)
        ev_card, ev_form = self._make_section_card("Evidence Capture & Gemini (.env)")
        self.cont_capture_chk = QCheckBox("Save incoming training frame every 2s while camera is unpaused")
        ev_form.addRow("Continuous 2s Capture", self.cont_capture_chk)

        self.max_incoming_spin = QSpinBox()
        self.max_incoming_spin.setRange(10, 10000)
        ev_form.addRow("Max Incoming Training Images", self.max_incoming_spin)

        gem_row = QHBoxLayout()
        self.gemini_key_input = QLineEdit()
        self.gemini_key_input.setEchoMode(QLineEdit.Password)
        self.gemini_key_input.setPlaceholderText("Stored in .env (GEMINI_API_KEY) — enter key to save/update .env")
        gem_row.addWidget(self.gemini_key_input, stretch=1)
        self.gemini_env_lbl = QLabel("")
        self.gemini_env_lbl.setObjectName("SecondaryText")
        gem_row.addWidget(self.gemini_env_lbl)
        ev_form.addRow("Gemini API Key (.env)", gem_row)
        root.addWidget(ev_card)

        # Action & Privacy Bar
        btns = QHBoxLayout()
        save_btn = QPushButton("Save Configuration")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self._save)
        btns.addWidget(save_btn)

        restore_btn = QPushButton("Reset Defaults")
        restore_btn.clicked.connect(self._restore_defaults)
        btns.addWidget(restore_btn)

        purge_btn = QPushButton("Purge Expired Incidents")
        purge_btn.clicked.connect(self._purge_expired)
        btns.addWidget(purge_btn)

        del_all_btn = QPushButton("Delete All Local Incidents")
        del_all_btn.setObjectName("DangerBtn")
        del_all_btn.clicked.connect(self._delete_all_incidents)
        btns.addWidget(del_all_btn)

        btns.addStretch(1)
        root.addLayout(btns)
        root.addStretch(1)

        scroll.setWidget(container)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    def _refresh_gemini_env_indicator(self) -> None:
        load_dotenv_file()
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if env_key:
            self.gemini_env_lbl.setText("Active (.env)")
            self.gemini_env_lbl.setStyleSheet("color: #35B779; font-size: 12px; font-weight: 600;")
        else:
            self.gemini_env_lbl.setText("Not set in .env")
            self.gemini_env_lbl.setStyleSheet("color: #707478; font-size: 12px;")

    def set_cameras(self, devices: List[CameraDeviceInfo], selected_idx: int) -> None:
        self.cam_combo.clear()
        if not devices:
            self.cam_combo.addItem("Default Camera (0)", 0)
            return
        sel_row = 0
        for r, d in enumerate(devices):
            self.cam_combo.addItem(f"{d.name} [{d.backend}]", d.index)
            if d.index == selected_idx:
                sel_row = r
        self.cam_combo.setCurrentIndex(sel_row)

    def refresh_model_choices(self, selected_path: str = "") -> None:
        self.model_combo.clear()
        self.model_combo.addItem("None (Rule-Based Only)", "")
        for folder in (PROJECT_ROOT / "models" / "exported", PROJECT_ROOT / "models" / "checkpoints"):
            if not folder.exists():
                continue
            for p in sorted(list(folder.glob("*.onnx")) + list(folder.glob("*.pt"))):
                rel = str(p.relative_to(PROJECT_ROOT))
                self.model_combo.addItem(f"{p.name} ({folder.name})", rel)
        idx = self.model_combo.findData(selected_path)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)

    def load_from_config(self, cfg: AppConfig) -> None:
        load_dotenv_file()
        self.refresh_model_choices(cfg.selected_model_path)
        res_idx = self.res_combo.findData((cfg.resolution_width, cfg.resolution_height))
        if res_idx >= 0:
            self.res_combo.setCurrentIndex(res_idx)
        fps_idx = self.fps_combo.findData(cfg.target_fps)
        if fps_idx >= 0:
            self.fps_combo.setCurrentIndex(fps_idx)
        self.max_hands_spin.setValue(cfg.max_num_hands)
        self.det_conf_spin.setValue(cfg.min_hand_detection_confidence)
        self.trk_conf_spin.setValue(cfg.min_tracking_confidence)
        self.seq_win_spin.setValue(cfg.gesture_sequence_window_sec)
        self.stab_spin.setValue(cfg.min_stage_stability_sec)
        self.interrupt_spin.setValue(cfg.max_tracking_interruption_sec)
        self.cooldown_spin.setValue(cfg.duplicate_alert_cooldown_sec)
        eng_idx = self.engine_combo.findData(cfg.active_engine)
        if eng_idx >= 0:
            self.engine_combo.setCurrentIndex(eng_idx)
        self.landmarks_chk.setChecked(cfg.show_landmarks)
        self.sound_chk.setChecked(cfg.alert_sound_enabled)
        self.retention_spin.setValue(cfg.data_retention_days)
        self.multi_person_chk.setChecked(cfg.multi_person_enabled)
        self.max_people_spin.setValue(cfg.max_people_per_camera)
        self.tracker_algo_combo.setCurrentText(cfg.tracker_algorithm)
        isz_idx = self.yolo_imgsz_combo.findData(cfg.yolo_imgsz)
        if isz_idx >= 0:
            self.yolo_imgsz_combo.setCurrentIndex(isz_idx)
        pb_idx = self.pose_backend_combo.findData(cfg.pose_backend)
        if pb_idx >= 0:
            self.pose_backend_combo.setCurrentIndex(pb_idx)
        self.extra_cams_input.setText(", ".join(str(i) for i in cfg.additional_camera_indices))
        self.cont_capture_chk.setChecked(cfg.continuous_training_capture_enabled)
        self.max_incoming_spin.setValue(cfg.max_incoming_training_images)
        env_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.gemini_key_input.setText(env_key or cfg.gemini_api_key)
        self._refresh_gemini_env_indicator()

    def _save(self) -> None:
        cur = self.config_manager.config
        w, h = self.res_combo.currentData()
        cam_idx = self.cam_combo.currentData()
        extra_cams: list[int] = []
        for tok in self.extra_cams_input.text().split(","):
            tok = tok.strip()
            if tok.isdigit():
                extra_cams.append(int(tok))

        entered_gem = self.gemini_key_input.text().strip()
        if entered_gem:
            save_env_key("GEMINI_API_KEY", entered_gem)
        self._refresh_gemini_env_indicator()

        new_cfg = AppConfig(
            camera_index=int(cam_idx if cam_idx is not None else cur.camera_index),
            resolution_width=int(w),
            resolution_height=int(h),
            target_fps=int(self.fps_combo.currentData()),
            mirror_preview=cur.mirror_preview,
            max_num_hands=self.max_hands_spin.value(),
            min_hand_detection_confidence=self.det_conf_spin.value(),
            min_hand_presence_confidence=cur.min_hand_presence_confidence,
            min_tracking_confidence=self.trk_conf_spin.value(),
            gesture_sequence_window_sec=self.seq_win_spin.value(),
            min_stage_stability_sec=self.stab_spin.value(),
            max_tracking_interruption_sec=self.interrupt_spin.value(),
            duplicate_alert_cooldown_sec=self.cooldown_spin.value(),
            active_engine=str(self.engine_combo.currentData()),
            show_landmarks=self.landmarks_chk.isChecked(),
            alert_sound_enabled=self.sound_chk.isChecked(),
            raw_video_recording_enabled=cur.raw_video_recording_enabled,
            data_retention_days=self.retention_spin.value(),
            selected_model_path=str(self.model_combo.currentData() or ""),
            trained_model_confidence_threshold=cur.trained_model_confidence_threshold,
            mediapipe_model_path=cur.mediapipe_model_path,
            multi_person_enabled=self.multi_person_chk.isChecked(),
            max_people_per_camera=self.max_people_spin.value(),
            tracker_algorithm=self.tracker_algo_combo.currentText(),
            yolo_model_path=cur.yolo_model_path,
            yolo_imgsz=int(self.yolo_imgsz_combo.currentData() or 416),
            person_conf_threshold=cur.person_conf_threshold,
            pose_backend=str(self.pose_backend_combo.currentData() or "disabled"),
            show_person_boxes=cur.show_person_boxes,
            show_pose_skeleton=cur.show_pose_skeleton,
            additional_camera_indices=extra_cams,
            continuous_training_capture_enabled=self.cont_capture_chk.isChecked(),
            continuous_capture_interval_sec=cur.continuous_capture_interval_sec,
            max_incoming_training_images=self.max_incoming_spin.value(),
            gemini_api_key="",  # Persisted safely in gitignored .env
            gemini_model=cur.gemini_model,
            gemini_auto_context_on_incident=cur.gemini_auto_context_on_incident,
        )
        try:
            saved = self.config_manager.save(new_cfg)
            self.config_saved.emit(saved)
            QMessageBox.information(self, "Settings Saved", "Settings validated, saved, and applied.")
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Configuration", str(exc))

    def _restore_defaults(self) -> None:
        cfg = self.config_manager.restore_defaults()
        self.load_from_config(cfg)
        self.config_saved.emit(cfg)
        QMessageBox.information(self, "Defaults Restored", "Default settings have been restored.")

    def _purge_expired(self) -> None:
        days = self.retention_spin.value()
        removed = self.incident_repo.purge_older_than(days)
        self.incidents_purged.emit()
        QMessageBox.information(self, "Retention Cleanup", f"Removed {removed} incidents older than {days} days.")

    def _delete_all_incidents(self) -> None:
        reply = QMessageBox.question(
            self,
            "Confirm Local Data Deletion",
            "Delete all stored incidents from the local SQLite database?",
        )
        if reply == QMessageBox.Yes:
            removed = self.incident_repo.delete_all()
            self.incidents_purged.emit()
            QMessageBox.information(self, "Deleted", f"Deleted {removed} local incident records.")
