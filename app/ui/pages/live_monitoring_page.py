"""Page 1: Live Monitoring — Monochrome Camera Workspace, Live Gesture Detection, System Health & Active Tracks."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.types import (
    CameraDeviceInfo,
    CameraHealthStatus,
    GestureClassification,
    MonitoringSnapshot,
)
from app.incidents.schemas import Incident
from app.ui.components.status_badge import apply_badge_style
from app.ui.components.video_widget import VideoFeedWidget


class LiveMonitoringPage(QWidget):
    start_requested = Signal(int)        # camera_index
    pause_toggled = Signal(bool)         # paused
    stop_requested = Signal()
    refresh_cameras_requested = Signal()
    landmarks_toggled = Signal(bool)
    person_boxes_toggled = Signal(bool)
    pose_toggled = Signal(bool)
    mirror_toggled = Signal(bool)
    manual_sos_requested = Signal()
    fullscreen_toggled = Signal(bool)
    stage2_feedback_submitted = Signal(bool, str)  # worked (bool), reason (str)

    def __init__(
        self,
        show_landmarks: bool = True,
        mirror_preview: bool = True,
        show_person_boxes: bool = True,
        show_pose_skeleton: bool = True,
    ) -> None:
        super().__init__()
        self._paused = False
        self._running = False
        self._fullscreen = False
        self._selected_camera_id: str | None = None
        self._last_stage_progress = 0
        self._stage2_prompt_active = False
        self._stage2_yes_count = 0
        self._stage2_no_count = 0
        self._stage2_timer = QTimer(self)
        self._stage2_timer.setSingleShot(True)
        self._stage2_timer.timeout.connect(self._on_stage2_timeout)
        self._build_ui(show_landmarks, mirror_preview, show_person_boxes, show_pose_skeleton)

    def _build_ui(
        self,
        show_landmarks: bool,
        mirror_preview: bool,
        show_person_boxes: bool,
        show_pose_skeleton: bool,
    ) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(14)

        # ── A. Camera Monitoring Area (Visual Priority) ──
        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        cam_card = QFrame()
        cam_card.setObjectName("Card")
        cam_lay = QVBoxLayout(cam_card)
        cam_lay.setContentsMargins(10, 8, 10, 10)
        cam_lay.setSpacing(8)

        # Camera Header Strip
        cam_hdr = QHBoxLayout()
        cam_title = QLabel("LIVE CAMERA FEED")
        cam_title.setObjectName("CardTitle")
        cam_hdr.addWidget(cam_title)

        self.cam_feed_badge = QLabel("Stopped")
        apply_badge_style(self.cam_feed_badge, "neutral", "Stopped")
        cam_hdr.addWidget(self.cam_feed_badge)
        cam_hdr.addStretch(1)

        self.fullscreen_btn = QPushButton("Fullscreen")
        self.fullscreen_btn.setCheckable(True)
        self.fullscreen_btn.clicked.connect(self._on_fullscreen_clicked)
        cam_hdr.addWidget(self.fullscreen_btn)
        cam_lay.addLayout(cam_hdr)

        self.video_widget = VideoFeedWidget("Camera monitoring stopped.")
        cam_lay.addWidget(self.video_widget, stretch=1)
        left_col.addWidget(cam_card, stretch=1)

        # Control Bar under Camera Feed
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_layout = QHBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(10, 8, 10, 8)
        ctrl_layout.setSpacing(8)

        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(155)
        ctrl_layout.addWidget(self.camera_combo)

        self.refresh_cam_btn = QPushButton("Scan")
        self.refresh_cam_btn.clicked.connect(self.refresh_cameras_requested.emit)
        ctrl_layout.addWidget(self.refresh_cam_btn)

        self.start_btn = QPushButton("Start Camera")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.clicked.connect(self._on_start)
        ctrl_layout.addWidget(self.start_btn)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self._on_pause)
        ctrl_layout.addWidget(self.pause_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        ctrl_layout.addWidget(self.stop_btn)

        self.landmarks_chk = QCheckBox("Hands")
        self.landmarks_chk.setChecked(show_landmarks)
        self.landmarks_chk.toggled.connect(self.landmarks_toggled.emit)
        ctrl_layout.addWidget(self.landmarks_chk)

        self.person_boxes_chk = QCheckBox("People")
        self.person_boxes_chk.setChecked(show_person_boxes)
        self.person_boxes_chk.toggled.connect(self.person_boxes_toggled.emit)
        ctrl_layout.addWidget(self.person_boxes_chk)

        self.pose_chk = QCheckBox("Pose")
        self.pose_chk.setChecked(show_pose_skeleton)
        self.pose_chk.toggled.connect(self.pose_toggled.emit)
        ctrl_layout.addWidget(self.pose_chk)

        self.mirror_chk = QCheckBox("Mirror")
        self.mirror_chk.setChecked(mirror_preview)
        self.mirror_chk.toggled.connect(self.mirror_toggled.emit)
        ctrl_layout.addWidget(self.mirror_chk)

        ctrl_layout.addStretch(1)

        self.sos_btn = QPushButton("Manual SOS")
        self.sos_btn.setObjectName("DangerBtn")
        self.sos_btn.clicked.connect(self.manual_sos_requested.emit)
        ctrl_layout.addWidget(self.sos_btn)

        left_col.addWidget(ctrl_card)
        root.addLayout(left_col, stretch=7)

        # ── Right Column: Detection, Health, Tracks & Alerts ──
        self.right_scroll = QScrollArea()
        self.right_scroll.setWidgetResizable(True)
        self.right_scroll.setMinimumWidth(330)
        self.right_scroll.setMaximumWidth(420)
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 4, 0)
        panel_layout.setSpacing(10)

        # Section B: Live Gesture Detection
        det_card = QFrame()
        det_card.setObjectName("Card")
        det_lay = QVBoxLayout(det_card)
        det_lay.setContentsMargins(14, 12, 14, 12)
        det_lay.setSpacing(7)

        det_hdr_row = QHBoxLayout()
        det_hdr = QLabel("LIVE GESTURE DETECTION")
        det_hdr.setObjectName("CardTitle")
        det_hdr_row.addWidget(det_hdr)
        det_hdr_row.addStretch(1)
        self.class_badge = QLabel("Monitoring")
        apply_badge_style(self.class_badge, "neutral", "Monitoring")
        det_hdr_row.addWidget(self.class_badge)
        det_lay.addLayout(det_hdr_row)

        self.gesture_lbl = QLabel("No hand detected")
        self.gesture_lbl.setStyleSheet("font-size: 16px; font-weight: 600; color: #F2F2F2; background: transparent;")
        self.gesture_lbl.setWordWrap(True)
        det_lay.addWidget(self.gesture_lbl)

        self.engine_lbl = QLabel("Engine: Rule-Based (Engine A)")
        self.engine_lbl.setObjectName("SecondaryText")
        self.engine_lbl.setWordWrap(True)
        det_lay.addWidget(self.engine_lbl)

        self.fallback_lbl = QLabel("")
        self.fallback_lbl.setStyleSheet("color: #E5A83B; font-size: 11px; background: transparent;")
        self.fallback_lbl.setWordWrap(True)
        self.fallback_lbl.setVisible(False)
        det_lay.addWidget(self.fallback_lbl)

        seq_lbl = QLabel("Signal-for-Help Sequence Progress (Stage 0/3 → 3/3)")
        seq_lbl.setObjectName("MutedText")
        det_lay.addWidget(seq_lbl)

        self.seq_bar = QProgressBar()
        self.seq_bar.setRange(0, 3)
        self.seq_bar.setValue(0)
        self.seq_bar.setFormat("%v / 3 Stages")
        det_lay.addWidget(self.seq_bar)

        stage_pills = QHBoxLayout()
        stage_pills.setSpacing(6)
        self.stage1_pill = QLabel("1. Open Palm")
        self.stage2_pill = QLabel("2. Thumb Tuck")
        self.stage3_pill = QLabel("3. Close Fist")
        for pill in (self.stage1_pill, self.stage2_pill, self.stage3_pill):
            pill.setAlignment(Qt.AlignCenter)
            apply_badge_style(pill, "neutral", pill.text())
            stage_pills.addWidget(pill)
        det_lay.addLayout(stage_pills)

        self.stage_feedback_lbl = QLabel("Waiting for Stage 1 (Open Palm).")
        self.stage_feedback_lbl.setObjectName("MutedText")
        self.stage_feedback_lbl.setWordWrap(True)
        det_lay.addWidget(self.stage_feedback_lbl)

        # Interactive Stage 2 Feedback Prompt ("Did it work?")
        self.stage2_prompt_box = QFrame()
        self.stage2_prompt_box.setObjectName("SurfaceSubtle")
        self.stage2_prompt_box.setVisible(False)
        s2_lay = QHBoxLayout(self.stage2_prompt_box)
        s2_lay.setContentsMargins(10, 8, 10, 8)
        s2_lay.setSpacing(8)

        self.stage2_q_lbl = QLabel("Stage 2 cleared — Did it work?")
        self.stage2_q_lbl.setStyleSheet("color: #F2F2F2; font-size: 12px; font-weight: 600; background: transparent;")
        s2_lay.addWidget(self.stage2_q_lbl, stretch=1)

        self.stage2_yes_btn = QPushButton("Yes")
        self.stage2_yes_btn.setObjectName("SuccessBtn")
        self.stage2_yes_btn.clicked.connect(lambda: self._resolve_stage2_feedback(True, "user_yes"))
        s2_lay.addWidget(self.stage2_yes_btn)

        self.stage2_no_btn = QPushButton("No")
        self.stage2_no_btn.setObjectName("DangerBtn")
        self.stage2_no_btn.clicked.connect(lambda: self._resolve_stage2_feedback(False, "user_no"))
        s2_lay.addWidget(self.stage2_no_btn)
        det_lay.addWidget(self.stage2_prompt_box)

        self.stage2_stats_lbl = QLabel("Stage 2 Feedback: Yes 0 | No 0")
        self.stage2_stats_lbl.setObjectName("MutedText")
        det_lay.addWidget(self.stage2_stats_lbl)

        panel_layout.addWidget(det_card)

        # Section C: System & Tracking Health (Compact Aligned Data Table)
        tel_card = QFrame()
        tel_card.setObjectName("Card")
        tel_lay = QGridLayout(tel_card)
        tel_lay.setContentsMargins(14, 12, 14, 12)
        tel_lay.setHorizontalSpacing(12)
        tel_lay.setVerticalSpacing(6)

        tel_hdr = QLabel("SYSTEM & TRACKING HEALTH")
        tel_hdr.setObjectName("CardTitle")
        tel_lay.addWidget(tel_hdr, 0, 0, 1, 2)

        def _row_lbl(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setObjectName("SecondaryText")
            return lbl

        self.health_badge = QLabel("Stopped")
        apply_badge_style(self.health_badge, "neutral", "Stopped")
        tel_lay.addWidget(_row_lbl("Monitoring Status"), 1, 0)
        tel_lay.addWidget(self.health_badge, 1, 1, alignment=Qt.AlignRight)

        self.hands_lbl = QLabel("0")
        self.hands_lbl.setObjectName("TelemetryCompact")
        tel_lay.addWidget(_row_lbl("Detected Hands"), 2, 0)
        tel_lay.addWidget(self.hands_lbl, 2, 1, alignment=Qt.AlignRight)

        self.quality_lbl = QLabel("0.00")
        self.quality_lbl.setObjectName("TelemetryCompact")
        tel_lay.addWidget(_row_lbl("Tracking Quality"), 3, 0)
        tel_lay.addWidget(self.quality_lbl, 3, 1, alignment=Qt.AlignRight)

        self.cam_fps_lbl = QLabel("0.0 FPS")
        self.cam_fps_lbl.setObjectName("TelemetryCompact")
        tel_lay.addWidget(_row_lbl("Camera FPS"), 4, 0)
        tel_lay.addWidget(self.cam_fps_lbl, 4, 1, alignment=Qt.AlignRight)

        self.inf_fps_lbl = QLabel("0.0 FPS")
        self.inf_fps_lbl.setObjectName("TelemetryCompact")
        tel_lay.addWidget(_row_lbl("Inference FPS"), 5, 0)
        tel_lay.addWidget(self.inf_fps_lbl, 5, 1, alignment=Qt.AlignRight)

        self.active_inc_lbl = QLabel("0")
        self.active_inc_lbl.setObjectName("TelemetryCompact")
        tel_lay.addWidget(_row_lbl("Active Incidents"), 6, 0)
        tel_lay.addWidget(self.active_inc_lbl, 6, 1, alignment=Qt.AlignRight)

        self.tracks_lbl = QLabel("0 (0 Obs / 0 Pred)")
        self.tracks_lbl.setObjectName("TelemetryCompact")
        tel_lay.addWidget(_row_lbl("Tracked People (≤5)"), 7, 0)
        tel_lay.addWidget(self.tracks_lbl, 7, 1, alignment=Qt.AlignRight)

        self.tracker_meta_lbl = QLabel("ByteTrack | Pose: Disabled")
        self.tracker_meta_lbl.setStyleSheet("color: #A1A1A1; font-size: 11px; background: transparent;")
        tel_lay.addWidget(_row_lbl("Tracker / Pose"), 8, 0)
        tel_lay.addWidget(self.tracker_meta_lbl, 8, 1, alignment=Qt.AlignRight)

        self.stage_lat_lbl = QLabel("0.0 / 0.0 / 0.0 ms")
        self.stage_lat_lbl.setStyleSheet(
            "color: #F2F2F2; font-size: 11px; font-family: Consolas; background: transparent;"
        )
        tel_lay.addWidget(_row_lbl("Det / Hand / Pose"), 9, 0)
        tel_lay.addWidget(self.stage_lat_lbl, 9, 1, alignment=Qt.AlignRight)

        panel_layout.addWidget(tel_card)

        # Section D: Active Person Tracking (Session-Only 6-Column Table)
        trk_card = QFrame()
        trk_card.setObjectName("Card")
        trk_lay = QVBoxLayout(trk_card)
        trk_lay.setContentsMargins(14, 10, 14, 10)
        trk_lay.setSpacing(6)
        trk_hdr = QLabel("ACTIVE PERSON TRACKING (SESSION-ONLY)")
        trk_hdr.setObjectName("CardTitle")
        trk_lay.addWidget(trk_hdr)

        self.tracks_table = QTableWidget(0, 6)
        self.tracks_table.setHorizontalHeaderLabels([
            "Track ID", "Zone", "Pose State", "Hands", "Confidence", "Status"
        ])
        self.tracks_table.setAlternatingRowColors(True)
        self.tracks_table.setShowGrid(False)
        self.tracks_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tracks_table.setSelectionMode(QTableWidget.NoSelection)
        self.tracks_table.verticalHeader().setVisible(False)
        self.tracks_table.verticalHeader().setDefaultSectionSize(26)
        hdr = self.tracks_table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeToContents)
        hdr.setStretchLastSection(True)
        self.tracks_table.setMinimumHeight(105)
        self.tracks_table.setMaximumHeight(165)
        trk_lay.addWidget(self.tracks_table)
        panel_layout.addWidget(trk_card)

        # Recent Alerts
        alerts_card = QFrame()
        alerts_card.setObjectName("Card")
        alerts_lay = QVBoxLayout(alerts_card)
        alerts_lay.setContentsMargins(14, 10, 14, 10)
        alerts_lay.setSpacing(6)

        alerts_hdr = QLabel("RECENT ALERTS")
        alerts_hdr.setObjectName("CardTitle")
        alerts_lay.addWidget(alerts_hdr)

        self.recent_alerts_list = QListWidget()
        self.recent_alerts_list.setMinimumHeight(130)
        alerts_lay.addWidget(self.recent_alerts_list)

        panel_layout.addWidget(alerts_card, stretch=1)

        self.right_scroll.setWidget(panel)
        root.addWidget(self.right_scroll, stretch=3)

    def _on_fullscreen_clicked(self, checked: bool) -> None:
        self._fullscreen = checked
        self.right_scroll.setVisible(not checked)
        self.fullscreen_btn.setText("Exit Fullscreen" if checked else "Fullscreen")
        self.fullscreen_toggled.emit(checked)

    def exit_fullscreen(self) -> None:
        if self._fullscreen:
            self.fullscreen_btn.setChecked(False)
            self._on_fullscreen_clicked(False)

    def set_cameras(self, devices: List[CameraDeviceInfo], selected_idx: int) -> None:
        self.camera_combo.clear()
        if not devices:
            self.camera_combo.addItem("Default Camera (0)", 0)
            return
        sel_row = 0
        for row, dev in enumerate(devices):
            self.camera_combo.addItem(f"{dev.name} [{dev.backend}]", dev.index)
            if dev.index == selected_idx:
                sel_row = row
        self.camera_combo.setCurrentIndex(sel_row)

    def set_monitoring_running(self, running: bool) -> None:
        self._running = running
        self._paused = False
        self.start_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running)
        self.pause_btn.setText("Pause")
        self.stop_btn.setEnabled(running)
        self.camera_combo.setEnabled(not running)
        if not running:
            if self._stage2_prompt_active:
                self._resolve_stage2_feedback(False, "monitoring_stopped")
            self._last_stage_progress = 0
            apply_badge_style(self.health_badge, "neutral", "Stopped")
            apply_badge_style(self.cam_feed_badge, "neutral", "Stopped")
            self.video_widget.clear_feed("Camera monitoring stopped.")
            self.cam_fps_lbl.setText("0.0 FPS")
            self.inf_fps_lbl.setText("0.0 FPS")
            self.hands_lbl.setText("0")
            self.tracks_lbl.setText("0 (0 Obs / 0 Pred)")
            self.tracks_table.setRowCount(0)
            self.seq_bar.setValue(0)
            self._update_stage_feedback(0)

    def _on_start(self) -> None:
        cam_idx = self.camera_combo.currentData()
        self.start_requested.emit(int(cam_idx if cam_idx is not None else 0))

    def _on_pause(self) -> None:
        self._paused = not self._paused
        self.pause_btn.setText("Resume" if self._paused else "Pause")
        if self._paused:
            apply_badge_style(self.health_badge, "warning", "Paused")
            apply_badge_style(self.cam_feed_badge, "warning", "Paused")
        self.pause_toggled.emit(self._paused)

    def update_snapshot(self, snap: MonitoringSnapshot) -> None:
        if not self._running:
            return
        selected_cam_idx = self.camera_combo.currentData()
        expected_cam_id = f"CAM_{int(selected_cam_idx) + 1:02d}" if selected_cam_idx is not None else snap.camera_id
        if snap.camera_id == expected_cam_id or self.camera_combo.count() <= 1:
            if snap.error_message and snap.camera_health in (
                CameraHealthStatus.ERROR,
                CameraHealthStatus.DISCONNECTED,
            ):
                self.video_widget.clear_feed(snap.error_message)
            else:
                self.video_widget.render_frame(
                    snap.frame_bgr,
                    snap.detected_hands,
                    snap.hand_states,
                    show_landmarks=self.landmarks_chk.isChecked(),
                    person_tracks=snap.person_tracks,
                    show_person_boxes=self.person_boxes_chk.isChecked(),
                    show_pose_skeleton=self.pose_chk.isChecked(),
                    overlay_banner=f"{snap.camera_id}  |  {snap.tracker_name}  |  VLM: {snap.vlm_status}",
                )

        self.gesture_lbl.setText(snap.primary_gesture)
        cls = snap.primary_classification
        if cls == GestureClassification.EMERGENCY:
            apply_badge_style(self.class_badge, "emergency", cls.value)
        elif cls in (GestureClassification.UNCONFIRMED, GestureClassification.EXPERIMENTAL_CUE):
            apply_badge_style(self.class_badge, "warning", cls.value)
        elif cls == GestureClassification.NORMAL:
            apply_badge_style(self.class_badge, "normal", cls.value)
        else:
            apply_badge_style(self.class_badge, "neutral", cls.value)

        self.engine_lbl.setText(f"Engine: {snap.active_engine_label}")
        if snap.fallback_reason:
            self.fallback_lbl.setText(snap.fallback_reason)
            self.fallback_lbl.setVisible(True)
        else:
            self.fallback_lbl.setVisible(False)

        prog = int(snap.primary_stage_progress)
        self.seq_bar.setValue(prog)
        self._update_stage_feedback(prog)
        self._handle_stage2_prompt(prog)

        if snap.camera_health == CameraHealthStatus.HEALTHY:
            apply_badge_style(self.health_badge, "normal", "Healthy (Active)")
            apply_badge_style(self.cam_feed_badge, "normal", f"{snap.camera_id} Active")
        elif snap.camera_health in (CameraHealthStatus.DEGRADED, CameraHealthStatus.PAUSED):
            apply_badge_style(self.health_badge, "warning", snap.camera_health.value)
            apply_badge_style(self.cam_feed_badge, "warning", snap.camera_health.value)
        elif snap.camera_health in (CameraHealthStatus.DISCONNECTED, CameraHealthStatus.ERROR):
            apply_badge_style(self.health_badge, "emergency", snap.camera_health.value)
            apply_badge_style(self.cam_feed_badge, "emergency", snap.camera_health.value)
        else:
            apply_badge_style(self.health_badge, "neutral", snap.camera_health.value)
            apply_badge_style(self.cam_feed_badge, "neutral", snap.camera_health.value)

        self.hands_lbl.setText(str(len(snap.detected_hands)))
        self.quality_lbl.setText(f"{snap.tracking_quality:.2f}")
        self.cam_fps_lbl.setText(f"{snap.camera_fps:.1f} FPS")
        self.inf_fps_lbl.setText(f"{snap.inference_fps:.1f} FPS")

        obs_cnt = sum(1 for t in snap.person_tracks if t.visibility_state.value == "Observed")
        pred_cnt = sum(1 for t in snap.person_tracks if t.visibility_state.value == "Predicted")
        self.tracks_lbl.setText(f"{len(snap.person_tracks)} ({obs_cnt} Obs / {pred_cnt} Pred)")
        self.tracker_meta_lbl.setText(f"{snap.tracker_name} | Pose: {snap.pose_backend}")
        self.stage_lat_lbl.setText(
            f"{snap.person_detector_ms:.1f} / {snap.hand_ms:.1f} / {snap.pose_ms:.1f} ms"
        )
        self.tracks_table.setRowCount(len(snap.person_tracks))
        for r_idx, trk in enumerate(snap.person_tracks):
            cx = 0.5 * (trk.bbox_xyxy[0] + trk.bbox_xyxy[2])
            zone = "Left" if cx < 0.33 else ("Right" if cx > 0.66 else "Center")
            pose_txt = "Pose OK" if trk.pose is not None else (
                trk.hand_states[0].gesture_name if trk.hand_states else "—"
            )
            st_val = trk.visibility_state.value
            st_item = QTableWidgetItem(st_val)
            if st_val == "Observed":
                st_item.setForeground(QColor("#35B779"))
            elif st_val == "Predicted":
                st_item.setForeground(QColor("#E5A83B"))
            else:
                st_item.setForeground(QColor("#707478"))

            self.tracks_table.setItem(r_idx, 0, QTableWidgetItem(trk.track_id))
            self.tracks_table.setItem(r_idx, 1, QTableWidgetItem(zone))
            self.tracks_table.setItem(r_idx, 2, QTableWidgetItem(pose_txt))
            self.tracks_table.setItem(r_idx, 3, QTableWidgetItem(str(len(trk.hands))))
            self.tracks_table.setItem(r_idx, 4, QTableWidgetItem(f"{trk.confidence:.2f}"))
            self.tracks_table.setItem(r_idx, 5, st_item)

    def _update_stage_feedback(self, prog: int) -> None:
        if prog >= 3:
            apply_badge_style(self.stage1_pill, "normal", "1. Palm ✓")
            apply_badge_style(self.stage2_pill, "normal", "2. Thumb ✓")
            apply_badge_style(self.stage3_pill, "emergency", "3. Closed ✓")
            self.stage_feedback_lbl.setStyleSheet("color: #E05252; font-size: 12px; font-weight: 600;")
            self.stage_feedback_lbl.setText("STAGE 3 CLEARED — Emergency Signal Confirmed.")
        elif prog == 2:
            apply_badge_style(self.stage1_pill, "normal", "1. Palm ✓")
            apply_badge_style(self.stage2_pill, "normal", "2. Thumb ✓")
            apply_badge_style(self.stage3_pill, "warning", "3. Close Fist")
            self.stage_feedback_lbl.setStyleSheet("color: #35B779; font-size: 12px; font-weight: 600;")
            self.stage_feedback_lbl.setText("STAGE 2 CLEARED — Close 4 fingers over thumb now!")
        elif prog == 1:
            apply_badge_style(self.stage1_pill, "normal", "1. Palm ✓")
            apply_badge_style(self.stage2_pill, "warning", "2. Tuck Thumb")
            apply_badge_style(self.stage3_pill, "neutral", "3. Close Fist")
            self.stage_feedback_lbl.setStyleSheet("color: #E5A83B; font-size: 12px; font-weight: 500;")
            self.stage_feedback_lbl.setText("Stage 1/3 cleared — Tuck thumb across palm.")
        else:
            apply_badge_style(self.stage1_pill, "neutral", "1. Open Palm")
            apply_badge_style(self.stage2_pill, "neutral", "2. Thumb Tuck")
            apply_badge_style(self.stage3_pill, "neutral", "3. Close Fist")
            self.stage_feedback_lbl.setStyleSheet("color: #707478; font-size: 12px;")
            self.stage_feedback_lbl.setText("Waiting for Stage 1 (Open Palm).")

    def _handle_stage2_prompt(self, prog: int) -> None:
        # Trigger "Did it work?" prompt every time we enter Stage 2
        if prog == 2 and self._last_stage_progress != 2:
            self._stage2_prompt_active = True
            self.stage2_prompt_box.setVisible(True)
            self._stage2_timer.start(6000)  # 6s window to respond before auto-No
        elif self._stage2_prompt_active and prog < 2 and self._last_stage_progress >= 2:
            # Sequence dropped/expired without completing all 3 stages and without response -> No
            self._resolve_stage2_feedback(False, "incomplete_without_stage3")
        self._last_stage_progress = prog

    def _on_stage2_timeout(self) -> None:
        if self._stage2_prompt_active:
            self._resolve_stage2_feedback(False, "no_response_timeout")

    def _resolve_stage2_feedback(self, worked: bool, reason: str) -> None:
        if not self._stage2_prompt_active:
            return
        self._stage2_prompt_active = False
        self._stage2_timer.stop()
        self.stage2_prompt_box.setVisible(False)
        if worked:
            self._stage2_yes_count += 1
            tag = "Yes"
        else:
            self._stage2_no_count += 1
            tag = f"No ({reason})"
        self.stage2_stats_lbl.setText(
            f"Stage 2 Feedback: Yes {self._stage2_yes_count} | No {self._stage2_no_count}  (Last: {tag})"
        )
        try:
            import json
            log_path = Path("SafeRide_Data") / "stage2_feedback.jsonl"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "worked": worked,
                            "reason": reason,
                        }
                    )
                    + "\n"
                )
        except Exception:
            pass
        self.stage2_feedback_submitted.emit(worked, reason)

    def update_incident_summary(self, active_count: int, recent: List[Incident]) -> None:
        self.active_inc_lbl.setText(str(active_count))
        self.recent_alerts_list.clear()
        if not recent:
            self.recent_alerts_list.addItem(QListWidgetItem("No incidents recorded yet."))
            return
        for inc in recent[:6]:
            item = QListWidgetItem(
                f"[{inc.status}] {inc.timestamp} — {inc.detected_gesture} ({inc.alert_source})"
            )
            self.recent_alerts_list.addItem(item)
