"""Main application window — Monochrome Top Bar, Sidebar Navigation, Fullscreen Mode & OS Location Sync."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.camera.usb_discovery import discover_usb_cameras
from app.core.config import AppConfig, ConfigManager
from app.core.env_loader import load_dotenv_file
from app.core.event_bus import EventBus
from app.core.types import CameraDeviceInfo
from app.database.connection import DatabaseManager
from app.database.repositories import (
    EvaluationRepository,
    EvidenceRepository,
    IncidentRepository,
    SessionRepository,
)
from app.evidence.storage import LocalEvidenceStore
from app.incidents.manager import IncidentManager
from app.incidents.schemas import Incident, IncidentStatus
from app.location.gps_provider import LocationFix, LocationService
from app.ui.components.alert_banner import EmergencyAlertBanner
from app.ui.components.status_badge import apply_badge_style
from app.ui.pages.analytics_page import AnalyticsPage
from app.ui.pages.evidence_page import EvidencePage
from app.ui.pages.incident_history_page import IncidentHistoryPage
from app.ui.pages.live_monitoring_page import LiveMonitoringPage
from app.ui.pages.settings_page import SettingsPage
from app.workers.monitoring_worker import MonitoringWorker

logger = logging.getLogger(__name__)

_NAV_PAGES = [
    ("Live Monitoring", "Real-Time Camera Feed & Temporal Gesture Detection"),
    ("Incident History", "Operator Incident Log & CSV Export"),
    ("Evidence", "Captured Frames, SHA-256 Verification & Location Map"),
    ("Analytics", "Measured Telemetry & Offline Model Evaluation"),
    ("Settings", "System Configuration, AI Engine & Privacy"),
]


class SafeRideMainWindow(QMainWindow):
    _location_ready = Signal(object)  # Optional[LocationFix]

    def __init__(self, config_manager: ConfigManager, db: DatabaseManager) -> None:
        super().__init__()
        load_dotenv_file()
        self.config_manager = config_manager
        self.db = db

        self.event_bus = EventBus()
        self.incident_repo = IncidentRepository(db)
        self.eval_repo = EvaluationRepository(db)
        self.session_repo = SessionRepository(db)
        self.evidence_repo = EvidenceRepository(db)

        cfg = self.config_manager.config
        self.evidence_store = LocalEvidenceStore(max_incoming_images=cfg.max_incoming_training_images)
        self.location_service = LocationService()

        self.incident_manager = IncidentManager(
            repo=self.incident_repo,
            event_bus=self.event_bus,
            cooldown_sec=cfg.duplicate_alert_cooldown_sec,
            sound_enabled=cfg.alert_sound_enabled,
        )

        self._monitoring_worker: MonitoringWorker | None = None
        self._devices: List[CameraDeviceInfo] = []

        self.setWindowTitle("SafeRide AI — Passenger Safety & Security Operations")
        self.resize(1366, 800)
        self.setMinimumSize(1100, 700)

        self._build_ui()
        self._connect_signals()
        self._refresh_cameras()
        self._refresh_incident_views()
        self._refresh_top_status_indicators()

        # Fetch Windows device location in background on startup & every 60 seconds
        self._request_location_refresh()
        self._loc_timer = QTimer(self)
        self._loc_timer.timeout.connect(self._request_location_refresh)
        self._loc_timer.start(60_000)

        # Escape exits fullscreen live camera view cleanly
        esc_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self)
        esc_shortcut.activated.connect(self.live_page.exit_fullscreen)

    def _build_ui(self) -> None:
        cfg = self.config_manager.config
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── Left Sidebar (#141516, 240px per design system) ──
        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(240)
        sb_lay = QVBoxLayout(self.sidebar)
        sb_lay.setContentsMargins(14, 18, 14, 14)
        sb_lay.setSpacing(6)

        brand_row = QHBoxLayout()
        brand_mark = QLabel("SR")
        brand_mark.setFixedSize(28, 28)
        brand_mark.setAlignment(Qt.AlignCenter)
        brand_mark.setStyleSheet(
            "background-color: #222426; color: #F2F2F2; border: 1px solid #343638; "
            "border-radius: 6px; font-weight: 700; font-size: 12px;"
        )
        brand_row.addWidget(brand_mark)

        title = QLabel("SafeRide AI")
        title.setObjectName("AppTitle")
        brand_row.addWidget(title)
        brand_row.addStretch(1)
        sb_lay.addLayout(brand_row)

        sub = QLabel("Security Operations Console")
        sub.setObjectName("AppSubtitle")
        sb_lay.addWidget(sub)
        sb_lay.addSpacing(14)

        self._nav_buttons: List[QPushButton] = []
        for idx, (label, _desc) in enumerate(_NAV_PAGES):
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setProperty("active", "true" if idx == 0 else "false")
            btn.clicked.connect(lambda _checked=False, i=idx: self._switch_page(i))
            sb_lay.addWidget(btn)
            self._nav_buttons.append(btn)

        sb_lay.addStretch(1)

        div = QFrame()
        div.setFrameShape(QFrame.HLine)
        div.setStyleSheet("background-color: #343638; max-height: 1px; border: none;")
        sb_lay.addWidget(div)

        self.sidebar_footer = QLabel(
            f"Version 2.0-dev  |  Mode: {cfg.active_engine.title()}\n"
            "Local offline processing enabled.\n"
            "Gestures are distress cues, not proof."
        )
        self.sidebar_footer.setObjectName("SidebarFooter")
        self.sidebar_footer.setWordWrap(True)
        sb_lay.addWidget(self.sidebar_footer)

        main_layout.addWidget(self.sidebar)

        # ── Right Column: Top Bar + Alert Banner + Page Stack ──
        right_shell = QWidget()
        right_col = QVBoxLayout(right_shell)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        # Monochrome Top Bar (52px per design system)
        self.top_bar = QFrame()
        self.top_bar.setObjectName("TopBar")
        self.top_bar.setFixedHeight(52)
        tb_lay = QHBoxLayout(self.top_bar)
        tb_lay.setContentsMargins(18, 8, 18, 8)
        tb_lay.setSpacing(10)

        self.page_context_lbl = QLabel(_NAV_PAGES[0][0])
        self.page_context_lbl.setObjectName("TopBarContext")
        tb_lay.addWidget(self.page_context_lbl)

        self.page_sub_lbl = QLabel(f"—  {_NAV_PAGES[0][1]}")
        self.page_sub_lbl.setObjectName("TopBarMeta")
        tb_lay.addWidget(self.page_sub_lbl)
        tb_lay.addStretch(1)

        self.top_gemini_badge = QLabel("Gemini: Local-Only")
        apply_badge_style(self.top_gemini_badge, "neutral", "Gemini: Local-Only")
        tb_lay.addWidget(self.top_gemini_badge)

        self.top_gps_badge = QLabel("Location: Checking")
        apply_badge_style(self.top_gps_badge, "neutral", "Location: Checking")
        tb_lay.addWidget(self.top_gps_badge)

        self.top_ops_badge = QLabel("System: Idle")
        apply_badge_style(self.top_ops_badge, "neutral", "System: Idle")
        tb_lay.addWidget(self.top_ops_badge)

        right_col.addWidget(self.top_bar)

        content_wrap = QWidget()
        content_lay = QVBoxLayout(content_wrap)
        content_lay.setContentsMargins(0, 0, 0, 0)
        content_lay.setSpacing(6)

        self.alert_banner = EmergencyAlertBanner()
        banner_pad = QVBoxLayout()
        banner_pad.setContentsMargins(16, 10, 16, 0)
        banner_pad.addWidget(self.alert_banner)
        content_lay.addLayout(banner_pad)

        self.stack = QStackedWidget()
        self.live_page = LiveMonitoringPage(
            show_landmarks=cfg.show_landmarks,
            mirror_preview=cfg.mirror_preview,
            show_person_boxes=cfg.show_person_boxes,
            show_pose_skeleton=cfg.show_pose_skeleton,
        )
        self.history_page = IncidentHistoryPage(self.incident_repo, self.incident_manager)
        self.evidence_page = EvidencePage(cfg, self.evidence_repo, self.evidence_store)
        self.analytics_page = AnalyticsPage(
            self.incident_repo, self.eval_repo, self.session_repo
        )
        self.settings_page = SettingsPage(self.config_manager, self.incident_repo)

        self.stack.addWidget(self.live_page)
        self.stack.addWidget(self.history_page)
        self.stack.addWidget(self.evidence_page)
        self.stack.addWidget(self.analytics_page)
        self.stack.addWidget(self.settings_page)
        content_lay.addWidget(self.stack, stretch=1)

        right_col.addWidget(content_wrap, stretch=1)
        main_layout.addWidget(right_shell, stretch=1)
        self.statusBar().showMessage("Ready — Local offline AI monitoring initialized.")

    def _connect_signals(self) -> None:
        # Live Monitoring controls
        self.live_page.start_requested.connect(self._start_monitoring)
        self.live_page.pause_toggled.connect(self._pause_monitoring)
        self.live_page.stop_requested.connect(self._stop_monitoring)
        self.live_page.refresh_cameras_requested.connect(self._refresh_cameras)
        self.live_page.landmarks_toggled.connect(self._on_landmarks_toggled)
        self.live_page.person_boxes_toggled.connect(self._on_person_boxes_toggled)
        self.live_page.pose_toggled.connect(self._on_pose_toggled)
        self.live_page.mirror_toggled.connect(self._on_mirror_toggled)
        self.live_page.manual_sos_requested.connect(self._on_manual_sos)
        self.live_page.fullscreen_toggled.connect(self._on_fullscreen_toggled)

        # EventBus -> UI
        self.event_bus.monitoring_snapshot.connect(self.live_page.update_snapshot)
        self.event_bus.performance_updated.connect(self.analytics_page.update_performance)
        self.event_bus.incident_created.connect(self._on_incident_created)
        self.event_bus.incident_updated.connect(self._on_incident_updated)
        self.event_bus.evidence_created.connect(lambda _rec: self.evidence_page.refresh_tiles())
        self.event_bus.camera_error.connect(self._on_camera_error)

        # Location & Evidence Map
        self._location_ready.connect(self._on_device_location_updated)
        self.evidence_page.refresh_location_requested.connect(self._request_location_refresh)

        # Alert banner & history
        self.alert_banner.acknowledge_requested.connect(self._on_acknowledge_banner)
        self.history_page.status_changed.connect(self._refresh_incident_views)

        # Settings
        self.settings_page.config_saved.connect(self._on_config_saved)
        self.settings_page.incidents_purged.connect(self._refresh_incident_views)

    def _on_fullscreen_toggled(self, full: bool) -> None:
        self.sidebar.setVisible(not full)
        self.top_bar.setVisible(not full)
        self.statusBar().setVisible(not full)

    def _request_location_refresh(self) -> None:
        self.location_service.refresh_async(on_result=lambda fix: self._location_ready.emit(fix))

    def _on_device_location_updated(self, fix: Optional[LocationFix]) -> None:
        if fix is not None:
            apply_badge_style(
                self.top_gps_badge,
                "normal",
                f"GPS: {fix.latitude:.3f}, {fix.longitude:.3f}",
            )
        else:
            apply_badge_style(self.top_gps_badge, "warning", "GPS: Unavailable")
        self.evidence_page.set_self_location(fix)

    def _refresh_top_status_indicators(self) -> None:
        load_dotenv_file()
        cfg = self.config_manager.config
        has_gem = bool(os.environ.get("GEMINI_API_KEY", "").strip() or cfg.gemini_api_key.strip())
        if has_gem:
            apply_badge_style(self.top_gemini_badge, "normal", "Gemini: .env Ready")
        else:
            apply_badge_style(self.top_gemini_badge, "neutral", "Gemini: Local-Only")
        self.sidebar_footer.setText(
            f"Version 2.0-dev  |  Mode: {cfg.active_engine.title()}\n"
            "Local offline processing enabled.\n"
            "Gestures are distress cues, not proof."
        )

    def _switch_page(self, idx: int) -> None:
        if idx != 0:
            self.live_page.exit_fullscreen()
        self.stack.setCurrentIndex(idx)
        title, desc = _NAV_PAGES[idx]
        self.page_context_lbl.setText(title)
        self.page_sub_lbl.setText(f"—  {desc}")
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("active", "true" if i == idx else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if idx == 1:
            self.history_page.refresh_table()
        elif idx == 2:
            self.evidence_page.refresh_tiles()
        elif idx == 3:
            self.analytics_page.refresh_all()
        elif idx == 4:
            self.settings_page.load_from_config(self.config_manager.config)

    def _refresh_cameras(self) -> None:
        if self._monitoring_worker and self._monitoring_worker.isRunning():
            self._devices = self._monitoring_worker.camera_manager.discover_devices(max_probe=6)
        else:
            self._devices = discover_usb_cameras(max_probe=6)
        sel = self.config_manager.config.camera_index
        self.live_page.set_cameras(self._devices, sel)
        self.settings_page.set_cameras(self._devices, sel)
        self.statusBar().showMessage(f"Discovered {len(self._devices)} USB camera device(s).")

    def _start_monitoring(self, camera_index: int) -> None:
        if self._monitoring_worker and self._monitoring_worker.isRunning():
            return
        cfg = self.config_manager.config
        if camera_index != cfg.camera_index:
            cfg.camera_index = camera_index
            self.config_manager.save(cfg)

        self._monitoring_worker = MonitoringWorker(
            config=cfg,
            event_bus=self.event_bus,
            incident_manager=self.incident_manager,
            session_repo=self.session_repo,
            evidence_store=self.evidence_store,
            evidence_repo=self.evidence_repo,
            location_service=self.location_service,
        )
        self._monitoring_worker.finished.connect(self._on_worker_finished)
        self._monitoring_worker.start()
        self.live_page.set_monitoring_running(True)
        apply_badge_style(self.top_ops_badge, "normal", f"Monitoring: CAM_{camera_index + 1:02d}")
        self.statusBar().showMessage(f"Monitoring started on Camera {camera_index}.")

    def _on_worker_finished(self) -> None:
        self.live_page.set_monitoring_running(False)
        apply_badge_style(self.top_ops_badge, "neutral", "System: Idle")

    def _pause_monitoring(self, paused: bool) -> None:
        if self._monitoring_worker:
            self._monitoring_worker.set_paused(paused)
            apply_badge_style(
                self.top_ops_badge,
                "warning" if paused else "normal",
                "System: Paused" if paused else "Monitoring: Active",
            )
            self.statusBar().showMessage("Monitoring paused." if paused else "Monitoring resumed.")

    def _stop_monitoring(self) -> None:
        if self._monitoring_worker:
            self._monitoring_worker.stop()
            self._monitoring_worker = None
        self.live_page.set_monitoring_running(False)
        apply_badge_style(self.top_ops_badge, "neutral", "System: Idle")
        self.statusBar().showMessage("Camera monitoring stopped.")

    def _on_landmarks_toggled(self, show: bool) -> None:
        cfg = self.config_manager.config
        cfg.show_landmarks = show
        self.config_manager.save(cfg)
        if self._monitoring_worker:
            self._monitoring_worker.set_show_landmarks(show)

    def _on_person_boxes_toggled(self, show: bool) -> None:
        cfg = self.config_manager.config
        cfg.show_person_boxes = show
        self.config_manager.save(cfg)

    def _on_pose_toggled(self, show: bool) -> None:
        cfg = self.config_manager.config
        cfg.show_pose_skeleton = show
        self.config_manager.save(cfg)

    def _on_mirror_toggled(self, mirror: bool) -> None:
        cfg = self.config_manager.config
        cfg.mirror_preview = mirror
        self.config_manager.save(cfg)
        if self._monitoring_worker:
            self._monitoring_worker.set_mirror(mirror)

    def _on_manual_sos(self) -> None:
        engine = (
            "Manual Operator Trigger"
            if not self._monitoring_worker
            else f"Manual SOS (Live: {self.config_manager.config.active_engine})"
        )
        inc = self.incident_manager.trigger_manual_sos(recognition_engine=engine)
        if self._monitoring_worker and self._monitoring_worker.isRunning():
            self._monitoring_worker.capture_evidence_for_incident(inc)

    def _on_incident_created(self, incident: Incident) -> None:
        self.alert_banner.show_incident(incident)
        self._refresh_incident_views()
        self.statusBar().showMessage(f"ALERT: {incident.detected_gesture} ({incident.incident_id})")

    def _on_incident_updated(self, incident: Incident) -> None:
        if incident.acknowledged_at:
            fix = self.location_service.get_current_location()
            ack_cid, ack_frame = (
                self._monitoring_worker.get_latest_frame_copy()
                if self._monitoring_worker and self._monitoring_worker.isRunning()
                else (None, None)
            )
            self.evidence_store.record_acknowledgment(
                incident_id=incident.incident_id,
                acknowledged_at=incident.acknowledged_at or datetime.now().isoformat(timespec="seconds"),
                ack_location=fix.to_dict() if fix else None,
                ack_frame_bgr=ack_frame,
                camera_id=ack_cid,
            )
            self.evidence_repo.update_acknowledgment(
                incident_id=incident.incident_id,
                acknowledged_at=incident.acknowledged_at,
                status=incident.status,
            )
        self._refresh_incident_views()

    def _on_acknowledge_banner(self, incident_id: str) -> None:
        self.incident_manager.update_status(incident_id, IncidentStatus.ACKNOWLEDGED)

    def _refresh_incident_views(self) -> None:
        counts = self.incident_repo.get_counts()
        recent = self.incident_repo.list_incidents(limit=10)
        self.live_page.update_incident_summary(counts["active"], recent)
        self.history_page.refresh_table()
        self.evidence_page.refresh_tiles()
        self.analytics_page.refresh_all()

    def _on_camera_error(self, msg: str) -> None:
        self.statusBar().showMessage(f"Camera Error: {msg}")
        QMessageBox.warning(self, "Camera / AI Monitoring Error", msg)

    def _on_config_saved(self, new_cfg: AppConfig) -> None:
        self.live_page.landmarks_chk.setChecked(new_cfg.show_landmarks)
        self.live_page.mirror_chk.setChecked(new_cfg.mirror_preview)
        self.evidence_page.config = new_cfg
        self.evidence_store.max_incoming_images = new_cfg.max_incoming_training_images
        self._refresh_top_status_indicators()
        if self._monitoring_worker:
            self._monitoring_worker.apply_config(new_cfg)

    def closeEvent(self, event) -> None:  # noqa: N802
        logger.info("Shutting down SafeRide AI...")
        self._loc_timer.stop()
        if self._monitoring_worker and self._monitoring_worker.isRunning():
            self._monitoring_worker.stop()
        super().closeEvent(event)
