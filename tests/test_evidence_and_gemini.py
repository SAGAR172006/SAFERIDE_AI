"""Tests for SafeRide_Data 2s incoming capture, Evidence storage, SHA-256, GPS, and Gemini fallback."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.ai.gemini_assist import GeminiVisionAssistant
from app.core.env_loader import load_dotenv_file, parse_dotenv, save_env_key
from app.database.connection import DatabaseManager
from app.database.repositories import EvidenceRecord, EvidenceRepository
from app.evidence.storage import LocalEvidenceStore, compute_sha256
from app.incidents.schemas import Incident
from app.location.gps_provider import LocationService, parse_windows_location_output


def test_2s_incoming_training_capture_and_cap(tmp_path: Path):
    store = LocalEvidenceStore(root_dir=tmp_path / "SafeRide_Data", max_incoming_images=10)
    frame = np.full((120, 160, 3), 120, dtype=np.uint8)
    for _ in range(13):
        p = store.save_training_incoming_frame("CAM_01", frame)
        assert p is not None and p.exists()
    assert store.count_incoming_images() == 10


def test_incident_evidence_save_sha256_location_and_ack(tmp_path: Path):
    data_root = tmp_path / "SafeRide_Data"
    store = LocalEvidenceStore(root_dir=data_root)
    db = DatabaseManager(tmp_path / "ev.db")
    ev_repo = EvidenceRepository(db)

    loc_svc = LocationService()
    assert loc_svc.get_current_location() is None  # Never invents coordinates
    fix = loc_svc.set_manual_or_gnss_fix(12.9716, 77.5946, accuracy_m=8.0, source="GNSS-Test")

    inc = Incident(
        incident_id="INC-20261218-114000-ABC123",
        timestamp="2026-12-18T11:40:00",
        detected_gesture="Complete Signal for Help",
        recognition_engine="Rule-Based (Engine A)",
        alert_source="AI Gesture",
    )
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    res = store.save_incident_evidence(inc, frame, camera_id="CAM_01", location=fix.to_dict())
    assert res.image_path.exists()
    assert res.manifest_path.exists()
    assert compute_sha256(res.image_path) == res.sha256

    ev_repo.create(
        EvidenceRecord(
            evidence_id=res.evidence_id,
            incident_id=res.incident_id,
            camera_id="CAM_01",
            timestamp=res.timestamp,
            detected_gesture=inc.detected_gesture,
            status="Detected",
            image_path=str(res.image_path),
            manifest_path=str(res.manifest_path),
            sha256=res.sha256,
            latitude=fix.latitude,
            longitude=fix.longitude,
            location_accuracy_m=fix.accuracy_m,
            location_source=fix.source,
        )
    )

    store.record_acknowledgment(
        incident_id=inc.incident_id,
        acknowledged_at="2026-12-18T11:40:12",
        ack_location=fix.to_dict(),
        ack_frame_bgr=frame,
        camera_id="CAM_01",
    )
    ev_repo.update_acknowledgment(inc.incident_id, "2026-12-18T11:40:12", "Acknowledged")

    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["camera_id"] == "CAM_01"
    assert manifest["acknowledged_at"] == "2026-12-18T11:40:12"
    assert "acknowledgment_snapshot" in manifest

    rows = ev_repo.list_records(camera_filter="CAM_01")
    assert len(rows) == 1
    assert rows[0].status == "Acknowledged"
    assert rows[0].latitude == 12.9716


def test_gemini_assistant_graceful_without_api_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("app.ai.gemini_assist.load_dotenv_file", lambda *a, **kw: tmp_path / ".env")
    assistant = GeminiVisionAssistant(api_key="")
    assert assistant.is_configured is False
    img = tmp_path / "sample.jpg"
    img.write_bytes(b"fake")
    res = assistant.analyze_environment_and_situation(img)
    assert res["ok"] is False
    assert "not configured" in res["error"].lower()


def test_dotenv_loader_and_gemini_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    save_env_key("GEMINI_API_KEY", "test-gem-key-123", dotenv_path=env_file)
    parsed = parse_dotenv(env_file)
    assert parsed["GEMINI_API_KEY"] == "test-gem-key-123"
    load_dotenv_file(dotenv_path=env_file, override=True)
    assert GeminiVisionAssistant().api_key == "test-gem-key-123"


def test_parse_windows_location_output():
    ok_out = "SYSDEV_OK:True|STATUS:Ready|PERM:Granted|UNK:False|LAT:12.98621|LON:77.71739|ACC:212"
    fix = parse_windows_location_output(ok_out)
    assert fix is not None
    assert abs(fix.latitude - 12.98621) < 1e-6
    assert abs(fix.longitude - 77.71739) < 1e-6
    assert fix.accuracy_m == 212.0
    assert fix.source == "Windows Location"

    denied = "SYSDEV_OK:False|STATUS:Disabled|PERM:Denied|UNK:True|LAT:NaN|LON:NaN|ACC:NaN"
    assert parse_windows_location_output(denied) is None
    assert parse_windows_location_output("") is None
