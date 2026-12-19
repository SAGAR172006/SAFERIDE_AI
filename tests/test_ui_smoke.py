"""Headless PySide6 application startup, Evidence tab + map click, and clean shutdown smoke test."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from app.core.config import ConfigManager
from app.database.connection import DatabaseManager
from app.database.repositories import EvidenceRecord
from app.evidence.storage import LocalEvidenceStore
from app.incidents.schemas import Incident
from app.ui.main_window import SafeRideMainWindow


def test_mainwindow_constructs_evidence_tab_and_closes_cleanly(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    cfg_mgr = ConfigManager(user_config_path=tmp_path / "cfg.json")
    db = DatabaseManager(db_path=tmp_path / "ui_test.db")
    win = SafeRideMainWindow(config_manager=cfg_mgr, db=db)

    # 5 tabs: Live Monitoring, Incident History, Evidence, Analytics, Settings (manual training tab removed)
    assert win.stack.count() == 5
    nav_texts = [b.text() for b in win._nav_buttons]
    assert nav_texts == ["Live Monitoring", "Incident History", "Evidence", "Analytics", "Settings"]

    # Create an evidence item and verify EvidencePage renders & handles click with GPS
    store = LocalEvidenceStore(root_dir=tmp_path / "SafeRide_Data")
    inc = Incident(
        incident_id="INC-20261218-114500-UITEST",
        timestamp="2026-12-18T11:45:00",
        detected_gesture="Manual SOS",
        recognition_engine="Manual Operator Trigger",
        alert_source="Manual SOS",
    )
    frame = np.full((120, 160, 3), 100, dtype=np.uint8)
    ev_res = store.save_incident_evidence(inc, frame, camera_id="CAM_01")
    rec = EvidenceRecord(
        evidence_id=ev_res.evidence_id,
        incident_id=ev_res.incident_id,
        camera_id="CAM_01",
        timestamp=ev_res.timestamp,
        detected_gesture=inc.detected_gesture,
        status="Detected",
        image_path=str(ev_res.image_path),
        manifest_path=str(ev_res.manifest_path),
        sha256=ev_res.sha256,
        latitude=12.9716,
        longitude=77.5946,
        location_accuracy_m=10.0,
        location_source="Test-GPS",
    )
    win.evidence_repo.create(rec)
    win.evidence_page.refresh_tiles()
    win.evidence_page._on_tile_clicked(rec)
    assert "Pinned INC-20261218-114500-UITEST (CAM_01)" in win.evidence_page.map_status_lbl.text()
    assert win.evidence_page.copy_sha_btn.isEnabled()
    win.evidence_page._set_status_filter("Active")
    assert len(win.evidence_page._records) == 1
    win.evidence_page._set_status_filter("All")
    assert win.evidence_page._detail_dialog is not None
    assert win.evidence_page._detail_dialog.isVisible()
    win.evidence_page._detail_dialog.close()

    win._on_manual_sos()
    assert win.incident_repo.get_counts()["manual_sos"] == 1

    # Verify self-location pin & fullscreen toggle work cleanly
    fix = win.location_service.set_manual_or_gnss_fix(12.98621, 77.71739, accuracy_m=150.0, source="Windows Location")
    win._on_device_location_updated(fix)
    assert "12.986" in win.top_gps_badge.text()
    assert win.evidence_page.my_loc_btn.isEnabled()

    win.live_page.fullscreen_btn.setChecked(True)
    win.live_page._on_fullscreen_clicked(True)
    assert win.sidebar.isHidden()
    win.live_page.exit_fullscreen()
    assert not win.sidebar.isHidden()

    # Verify Stage 2 "Did it work?" prompt and auto-No on incomplete drop / Yes click
    win.live_page._handle_stage2_prompt(0)  # Reset before next Stage 2 entry
    win.live_page._handle_stage2_prompt(2)
    assert win.live_page._stage2_prompt_active is True
    assert not win.live_page.stage2_prompt_box.isHidden()
    win.live_page.stage2_yes_btn.click()
    assert win.live_page._stage2_yes_count == 1
    assert win.live_page._stage2_prompt_active is False

    win.live_page._handle_stage2_prompt(0)  # Reset before next Stage 2 entry
    win.live_page._handle_stage2_prompt(2)
    assert win.live_page._stage2_prompt_active is True
    win.live_page._handle_stage2_prompt(0)  # Dropped before Stage 3 without response -> No
    assert win.live_page._stage2_no_count == 1
    assert win.live_page._stage2_prompt_active is False

    win.close()
    app.processEvents()
